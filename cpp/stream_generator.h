// StreamGenerator — owns all MLX work for the live morph instrument (C++).
//
// MLX binds compute streams to the creating thread, so EVERY MLX call (model
// loads, ticks, decode) happens on this one worker thread. The audio callback
// never touches MLX; it only reads the AudioRing this thread fills.
//
// Loop each iteration:
//   1. apply pending control changes (denoise, shared curves, prompt) at a tick
//      boundary, so mutations serialize with the tick.
//   2. keep the ring full: submit a fresh morph slot for each free slot.
//   3. tick() one denoising step across all in-flight slots.
//   4. on a finished latent: MSE-skip check, else cyclic-decode + interior crop
//      -> write_loop into AudioRing.
//
// Port of realtime/runtime/generator.py (sm-music + SAME-S only). Loads its own
// orch::Pipeline (SmMusic family) for T5Gemma + conditioner + dit_sm + SAME-S,
// then drives a stream::StreamPipeline.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <mlx/array.h>
#include <mlx/dtype.h>

#include "audio_ring.h"
#include "sa3_orchestrator.h"
#include "stream.h"
#include "stream_generator_logic.h"
#include "stream_ode.h"

namespace sa3 {
namespace rt {

namespace mx = mlx::core;

struct GenConfig {
    // Live = sm-music DiT + SAME-S codec (fast ~30ms/step, weaker text-following);
    // Quality = medium DiT + SAME-L codec (~270ms/step, much stronger style
    // transfer — dubstep-vs-rock spectral cos 0.26 vs 0.46 for sm-music, and
    // cleaner peaks). Both share the streaming pipeline; only the model set + the
    // codec decode params differ.
    orch::Family family   = orch::Family::SmMusic;
    float    seconds      = 8.0f;
    int      steps        = 8;
    int      depth        = 2;
    float    amount       = 0.5f;    // Morph img2img sigma, direct in [0,1]
    float    denoise      = 0.3f;    // (unused) legacy base sigma; Amount->sigma now maps
                                     // the img2img init directly (see sigma_for_amount).
    float    scan_denoise = 0.85f;   // unused legacy playthrough sigma
    std::string prompt;
    uint64_t seed_base    = 1000;
    float    margin_s     = 0.0f;    // interior-windowing margin per side (0 = cyclic decode)
    float    loop_xfade_s = 0.15f;   // tail->head fold for the interior seam
    bool     evolve       = false;   // false = fixed seed; true = advance each morph
    // Drift/feedback loop mode (self-generating, no source audio needed): each
    // render's finished latent becomes the next render's a2a source_latent at
    // sigma=drift_sigma; the very first render is t2a (no source_latent, sigma=1).
    // Mutually exclusive with scanning_ (computed false in setup() when drift).
    bool     drift        = false;
    float    drift_sigma  = 0.35f;
    // Fixed-noise text-to-audio loop mode. No source or feedback latent: each
    // dirty render starts from seed_base (or the seed selected by New Noise).
    // Mutually exclusive with drift.
    bool     loop         = false;
    float    mse_skip     = 5e-4f;   // skip decode when consecutive latents barely move
    bool     cyclic       = true;    // seamless-loop decode (wrap-around context)
    // Classifier-free guidance strength applied WHEN a non-empty style prompt is
    // set. cfg=1 (no prompt) is source-preserving free variation; cfg>1 transfers
    // style. Measured sweet spot for this streaming SDE path is ~2.0: dubstep-vs-
    // rock spectral cos 0.46 (strong, distinct), peaks ~1.2 (the output limiter
    // in MorphEngine handles the residual). cfg=5 over-drove to peak ~2.5 =
    // clipped distortion where every prompt sounded the same. Only effective with
    // Character toward "explore" (the SDE re-noise path); Character="preserve"
    // re-anchors to source and ignores the prompt by design. Doubles the per-tick
    // forward (cond + uncond) only while a prompt is active.
    float    cfg_styled   = 4.0f;
    float    apg          = 1.0f;    // adaptive projected guidance (1=full)
    mx::Dtype dtype       = mx::float16;
};

struct GenStats {
    long ticks = 0, completions = 0, decodes = 0, skips = 0;
    double tick_ms = 0.0, decode_ms = 0.0;
    // Scan telemetry (sliding window over a track longer than the window). The
    // playhead's track position = scan_start + (ring.total_read() - chunk_base).
    long scan_start = 0;        // current chunk's source start (samples into the full track)
    long chunk_base = 0;        // current chunk's OUTPUT base (play position where its interior starts)
    int  window_samples = 0;    // window length (samples)
    long full_samples = 0;      // full track length (samples); <=window => not scanning
};

class StreamGenerator {
public:
    // models_dir holds the sm-music + SAME-S safetensors (and t5gemma).
    // source: planar [ch][samples] fp32 at SAMPLE_RATE, in [-1, 1].
    StreamGenerator(AudioRing& ring, std::string models_dir,
                    std::vector<std::vector<float>> source, GenConfig cfg);
    ~StreamGenerator();

    void start();                          // spawns the worker thread
    void stop();                           // signals + joins
    bool wait_ready(double timeout_s);     // blocks until first loop is audible

    // Set if run() caught an exception (e.g. model files not found) and exited
    // early; wait_ready() then returns false immediately rather than timing out.
    const std::string& last_error() const { return last_error_; }

    // Control API (any thread).
    void set_amount(float v);           // Amount: direct img2img sigma in [0,1]
    void set_cfg(float v);              // CFG strength used to build the styled target
    void set_shared_curve(const std::string& name, float value);   // velocity_scale
    void clear_shared_curve(const std::string& name);
    void set_prompt(const std::string& text);
    void set_noise_drift(bool on);

    // Contrastive bending dial (medium/"Quality" DiT only, layers 4-11; a no-op
    // for the Live/sm-music family). dim_idx in [0,5), order matches
    // contraster_data_medium/dimensions.json: Harmonic Brightness, Melodic
    // Activity, Textural Density, Rhythmic Intensity, Register. value==1.0 is
    // neutral (no bending for that dimension).
    void set_bending_scale(int dim_idx, float value);

    // Drift loop mode: how far each new render departs from the previous one
    // (a2a init sigma for renders after the first). Clamped to [0,1]. Live, no
    // reload. No-op outside drift mode.
    void set_drift(float sigma);

    // Fixed Loop mode: advance the fixed noise seed and request one rerender.
    // Multiple changes while a render is active coalesce into one follow-up.
    void new_noise();

    // Peaks (mono, downsampled to kLoopPeaksN) of the most recently completed
    // drift render, for a live waveform display. Empty outside drift mode / before
    // the first render completes.
    std::vector<float> get_loop_peaks() const;

    GenStats stats() const;

private:
    void run();                            // worker thread entry
    void setup();                          // model load (on worker thread)
    void encode_prompt(const std::string& text);
    void encode_window(long start_sample);  // encode init_latents_ from track[start:start+window]
    mx::array encode_window_latent(long start_sample);   // ...returns the latent (scan: per-chunk source)
    void static_tick();                     // one iteration: looping morph (source <= one window)
    void scan_tick();                       // one iteration: forward-streaming playthrough
    void drift_tick();                      // one iteration: self-generating drift/feedback loop
    void loop_tick();                       // one iteration: fixed-noise text-to-audio loop
    bool apply_scan_controls();             // re-encode prompt + velocity; true if prompt changed
    // Submit one clean windowed img2img (init-mix source to sigma, then text trajectory).
    void submit_window(const mx::array& source, float sigma);
    // Windowed decode of a sub-range [off, off+win] (latent frames) -> planar audio.
    std::vector<std::vector<float>> decode_window(const mx::array& lat, int off_frames, int win_frames);
    void submit_morph();                    // short-loop: clean img2img of the loop at sigma(Amount)
    void submit_drift();                    // drift loop: t2a (first) or a2a-from-prev (sigma=drift)
    void submit_loop();                     // fixed Loop: t2a from the selected seed
    void apply_shared_curves();
    void apply_pending_bending();           // forward pending set_bending_scale() calls to pipe_
    std::vector<std::vector<float>> decode_crop(const mx::array& lat);

    AudioRing& ring_;
    std::string models_dir_;
    std::vector<std::vector<float>> src_;
    GenConfig cfg_;

    std::thread thread_;
    std::atomic<bool> running_{true};
    std::atomic<bool> ready_{false};
    std::string last_error_;   // set by run() if setup()/the tick loop throws

    // Control state (guarded by ctrl_mutex_).
    mutable std::mutex ctrl_mutex_;
    float morph_amount_   = 0.5f;           // Amount (0..1): direct img2img sigma
    bool amount_changed_ = false;
    float cfg_styled_     = 4.0f;           // CFG strength (text guidance) when a prompt is set
    std::optional<float> velocity_scale_;   // nullopt = inactive (Motion)
    std::array<std::optional<float>, 5> pending_bending_;  // set_bending_scale() staging
    std::optional<std::string> new_prompt_;
    bool evolve_;
    float drift_sigma_ = 0.35f;             // Drift: a2a continuation sigma (set_drift)
    GenStats stats_;

    // MLX/model state (worker thread only).
    std::unique_ptr<orch::Pipeline> pipe_models_;
    std::unique_ptr<stream::StreamPipeline> pipe_;
    stream::DiTForward dit_fwd_;             // bound DiT forward (model-agnostic)
    // Codec decode bound to the active family: (latents[1,256,T], chunk, ovl,
    // cyclic) -> patches [1,512,T*16]. Lets decode_crop stay family-agnostic.
    std::function<mx::array(const mx::array&, int, int, bool)> codec_decode_;
    int gen_T_ = 0;
    int crop_start_ = 0;       // interior-window start (samples)
    int loop_samples_ = 0;     // interior length played back (samples) == window length

    // Traveling window: when the source is longer than one window, slide the
    // window forward through the track as playback advances (a 1x restyled
    // playthrough). scanning_ gates it; scan_start_ is the current window's start
    // sample into the full src_; last_boundary_pos_ is the ring play cursor at the
    // last advance (a window of playback == one boundary).
    bool scanning_ = false;
    long scan_start_ = 0;
    long last_boundary_pos_ = 0;
    int chunk_ = 8, ovl_ = 2;  // codec decode params (SAME-S 8/2, SAME-L 128/2)
    uint64_t seed_ = 0;
    std::optional<mx::array> init_latents_;
    std::optional<mx::array> cross_;
    std::optional<mx::array> gcond_;
    std::optional<mx::array> neg_cross_;    // null (empty-prompt) conditioning for CFG
    std::optional<mx::array> secs_e_;
    std::optional<mx::array> last_latent_;   // static-loop mode: last finished latent
    bool morph_zero_active_ = false;
    bool prompt_active_ = false;            // non-empty style prompt -> enable CFG
    // Set by apply_pending_bending() when a bending scale actually changed; makes
    // static_tick() decode the next finished latent even if its MSE vs last_latent_
    // is below mse_skip (bending's per-step perturbation can be smaller than the
    // skip threshold, which would otherwise make the dial feel inert).
    bool bending_changed_ = false;

    // Drift loop mode: the previous render's finished latent, fed back as the next
    // render's a2a source_latent (sigma=drift_sigma_). nullopt before the first
    // render completes (forces t2a).
    std::optional<mx::array> drift_prev_latent_;

    // Fixed Loop mode. Accessed under ctrl_mutex_. Setters only mark dirty;
    // loop_tick owns the single active request and consumes dirty on submit.
    logic::DirtyRenderGate loop_gate_;

    // Peaks of the most recently decoded drift render (see get_loop_peaks()).
    // Guarded by ctrl_mutex_.
    static constexpr int kLoopPeaksN = 220;
    std::vector<float> loop_peaks_;

    // Playthrough = streaming img2img. Each window is a clean img2img generation
    // (init-mix at sigma(Amount), text-conditioned trajectory) banked as a FINISHED
    // latent and windowed-decoded at the playhead. The pipe builds the NEXT window one
    // window ahead (next_pending_); at the overlap we crossfade cur->next windows.
    std::optional<mx::array> cur_latent_;    // current window: finished img2img latent
    std::optional<mx::array> next_latent_;   // next window: finished img2img latent
    bool next_pending_ = false;              // a next window is generating / ready
    long next_base_ = 0, next_scan_ = 0;     // incoming window's play-base / source-start
    long xfade_start_ = -1;                  // playhead where the cur->next crossfade began
};

}  // namespace rt
}  // namespace sa3
