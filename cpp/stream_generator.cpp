// StreamGenerator — implementation. Port of realtime/runtime/generator.py.
#include "stream_generator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include <mlx/mlx.h>

#include "dit_sm.h"
#include "sa3_pipeline.h"      // patched_decode, apply_prompt_padding
#include "samel_common.h"      // to_row_contiguous
#include "sames_decoder.h"     // sames::decode_chunked

namespace sa3 {
namespace rt {

static constexpr int CYCLIC_PAD = 8;   // latent frames of wrap-around context

// ── length plan: gen = loop + 2*margin, all even for SAME-S ──────────
static void plan_lengths(float seconds, float margin_s, int& gen_T,
                         int& margin_T, int& loop_T) {
    auto even_ceil = [](float s) {
        int f = std::max(2, (int)std::ceil(s * orch::SAMPLE_RATE / orch::SAMPLES_PER_LATENT));
        return f + (f % 2);
    };
    loop_T = even_ceil(seconds);
    int m = std::max(0, (int)std::lround(margin_s * orch::SAMPLE_RATE / orch::SAMPLES_PER_LATENT));
    margin_T = (m / 2) * 2;
    gen_T = loop_T + 2 * margin_T;
}

// patch_audio: rearrange("b c (l h) -> b (c h) l", h=patch). (1,2,T)->(1,512,T/256).
static mx::array patch_audio(const mx::array& audio, int patch = 256) {
    const int B = audio.shape()[0], C = audio.shape()[1], T = audio.shape()[2];
    const int L = T / patch;
    mx::array x = mx::reshape(audio, {B, C, L, patch});
    x = mx::transpose(x, {0, 1, 3, 2});               // (B, C, patch, L)
    return mx::reshape(x, {B, C * patch, L});
}

// cyclic_decode: pad latent with wrap-around context, decode, trim audio margins.
static mx::array cyclic_decode(const sames::SAMESDecoder& dec, const mx::array& lat,
                               int chunk, int ovl, int pad = CYCLIC_PAD) {
    const int C = lat.shape()[1], T = lat.shape()[2];
    mx::array head = mx::slice(lat, {0, 0, T - pad}, {1, C, T});
    mx::array tail = mx::slice(lat, {0, 0, 0}, {1, C, pad});
    mx::array padded = mx::concatenate({head, lat, tail}, 2);   // [1, C, T+2*pad]
    const int Tp = padded.shape()[2];
    const int kernel = chunk + 2 * ovl;
    mx::array patches = (Tp > kernel) ? sames::decode_chunked(dec, padded, chunk, ovl)
                                      : dec(padded);
    const int W = patches.shape()[2];
    return mx::slice(patches, {0, 0, pad * 16}, {1, patches.shape()[1], W - pad * 16});
}

// Drift loop safety clamp (matches Python's _do_render): if a render's peak exceeds
// 1.0, scale the whole buffer down to `target` rather than letting it clip.
static void normalize_peak(std::vector<std::vector<float>>& audio, float target) {
    float peak = 0.0f;
    for (auto& ch : audio) for (float v : ch) peak = std::max(peak, std::fabs(v));
    if (peak > 1.0f) {
        float g = target / peak;
        for (auto& ch : audio) for (float& v : ch) v *= g;
    }
}

// Downsample decoded (planar, multi-channel) audio to n peak (max-abs) buckets
// across all channels, for a live waveform display.
static std::vector<float> compute_peaks(const std::vector<std::vector<float>>& audio, int n) {
    if (audio.empty() || audio[0].empty() || n <= 0) return {};
    const size_t total = audio[0].size();
    std::vector<float> peaks(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) {
        size_t start = total * static_cast<size_t>(i) / static_cast<size_t>(n);
        size_t end   = total * static_cast<size_t>(i + 1) / static_cast<size_t>(n);
        end = std::max(end, start + 1);
        end = std::min(end, total);
        float m = 0.0f;
        for (const auto& ch : audio)
            for (size_t s = start; s < end; ++s) m = std::max(m, std::fabs(ch[s]));
        peaks[static_cast<size_t>(i)] = m;
    }
    return peaks;
}

StreamGenerator::StreamGenerator(AudioRing& ring, std::string models_dir,
                                 std::vector<std::vector<float>> source, GenConfig cfg)
    : ring_(ring), models_dir_(std::move(models_dir)), src_(std::move(source)),
      cfg_(cfg), morph_amount_(logic::amount_to_sigma(cfg.amount)),
      cfg_styled_(cfg.cfg_styled), evolve_(cfg.evolve),
      drift_sigma_(cfg.drift_sigma), seed_(cfg.seed_base),
      loop_gate_(cfg.seed_base) {}

StreamGenerator::~StreamGenerator() { stop(); }

void StreamGenerator::start() {
    thread_ = std::thread(&StreamGenerator::run, this);
}

void StreamGenerator::stop() {
    running_.store(false);
    if (thread_.joinable()) thread_.join();
}

bool StreamGenerator::wait_ready(double timeout_s) {
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::duration<double>(timeout_s);
    while (!ready_.load()) {
        if (!running_.load()) return false;  // run() exited early (see last_error())
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

// ── control API ──────────────────────────────────────────────────────
void StreamGenerator::set_amount(float v) {
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    const float amount = logic::amount_to_sigma(v);
    amount_changed_ = amount_changed_ || amount != morph_amount_;
    morph_amount_ = amount;
}
void StreamGenerator::set_cfg(float v) {
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    cfg_styled_ = v;
    if (cfg_.loop) loop_gate_.mark_dirty();
}
void StreamGenerator::set_shared_curve(const std::string& name, float value) {
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    if (name == "velocity_scale") {
        velocity_scale_ = value;
        if (cfg_.loop) loop_gate_.mark_dirty();
    }
}
void StreamGenerator::clear_shared_curve(const std::string& name) {
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    if (name == "velocity_scale") {
        velocity_scale_.reset();
        if (cfg_.loop) loop_gate_.mark_dirty();
    }
}
void StreamGenerator::set_prompt(const std::string& text) {
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    new_prompt_ = text;
    if (cfg_.loop) loop_gate_.mark_dirty();
}
void StreamGenerator::set_noise_drift(bool on) {
    std::lock_guard<std::mutex> lk(ctrl_mutex_); evolve_ = on;
}
void StreamGenerator::set_bending_scale(int dim_idx, float value) {
    if (dim_idx < 0 || dim_idx >= 5) return;
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    pending_bending_[static_cast<size_t>(dim_idx)] = value;
    if (cfg_.loop) loop_gate_.mark_dirty();
}
void StreamGenerator::set_drift(float sigma) {
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    drift_sigma_ = std::clamp(sigma, 0.0f, 1.0f);
}
void StreamGenerator::new_noise() {
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    if (cfg_.loop) loop_gate_.new_noise();
}
std::vector<float> StreamGenerator::get_loop_peaks() const {
    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    return loop_peaks_;
}
GenStats StreamGenerator::stats() const {
    std::lock_guard<std::mutex> lk(ctrl_mutex_); return stats_;
}

// ── setup (worker thread) ────────────────────────────────────────────
void StreamGenerator::setup() {
    const int src_n0 = src_.empty() ? 0 : (int)src_[0].size();
    int margin_T, loop_T;
    if (cfg_.drift || cfg_.loop) {
        // Self-generating drift loop: no source audio and no interior margins — the
        // entire generated latent IS the loop (cyclic-decoded for a seamless wrap).
        scanning_ = false;
        plan_lengths(cfg_.seconds, 0.0f, gen_T_, margin_T, loop_T);
        crop_start_ = 0;
        loop_samples_ = gen_T_ * orch::SAMPLES_PER_LATENT;
    } else {
        // Playthrough (source longer than the window) needs INTERIOR margins so the
        // playhead never reads SA3's intro/outro fade at a chunk edge (else the chunk
        // crossfade fades into silence). Static loops cyclic-decode instead, so keep
        // their configured margin (0 by default).
        scanning_ = ((float)src_n0 / orch::SAMPLE_RATE > cfg_.seconds + 0.05f);
        if (scanning_ && cfg_.margin_s <= 0.0f) cfg_.margin_s = 0.75f;

        plan_lengths(cfg_.seconds, cfg_.margin_s, gen_T_, margin_T, loop_T);
        crop_start_ = margin_T * orch::SAMPLES_PER_LATENT;
        loop_samples_ = loop_T * orch::SAMPLES_PER_LATENT;
    }
    const int gen_samples = gen_T_ * orch::SAMPLES_PER_LATENT;
    const float gen_seconds = (float)gen_samples / orch::SAMPLE_RATE;

    // Load the model family: Live (sm-music + SAME-S) or Quality (medium + SAME-L).
    auto p = [&](const char* n) { return models_dir_ + "/" + n; };
    const bool quality = (cfg_.family == orch::Family::Medium);
    pipe_models_ = std::make_unique<orch::Pipeline>(quality
        ? orch::load_pipeline(
              p("t5gemma_f16.safetensors"), p("dit_medium_f16.safetensors"),
              p("same_l_encoder_f32.safetensors"), p("same_l_decoder_f32.safetensors"),
              orch::Family::Medium, cfg_.dtype)
        : orch::load_pipeline(
              p("t5gemma_f16.safetensors"), p("dit_sm-music_f16.safetensors"),
              p("same_s_encoder_f32.safetensors"), p("same_s_decoder_f32.safetensors"),
              orch::Family::SmMusic, cfg_.dtype));

    scan_start_ = 0;
    last_boundary_pos_ = 0;
    // sets init_latents_ (static loop); scan re-encodes per chunk. Drift has no
    // source audio — its first render is t2a (no init_latents_ needed).
    if (!cfg_.drift && !cfg_.loop) encode_window(0);

    // Conditioner: condition on the TRUE generated duration (so SA3's intro/outro
    // lands in the cropped margins).
    secs_e_ = mx::astype(pipe_models_->conditioner.seconds_embedder(gen_seconds), cfg_.dtype);
    encode_prompt(cfg_.prompt);

    // Codec decode params + DiT forward binding, per family. SAME-S: chunk=8/2;
    // SAME-L: chunk=128/8 (its larger receptive field). The DiT call signature is
    // identical across families, so a std::function captures either.
    if (quality) {
        chunk_ = 128; ovl_ = 8;
        auto& dit = *pipe_models_->dit_medium;
        dit_fwd_ = [&dit](const mx::array& x, const mx::array& t,
                          const mx::array& c, const mx::array& g,
                          const std::optional<mx::array>& bending) {
            return dit(x, t, c, g, /*local_add_cond=*/std::nullopt, bending);
        };
        auto& d = *pipe_models_->samel_decoder;
        codec_decode_ = [&d](const mx::array& lat, int chunk, int ovl, bool /*cyclic*/) {
            // SAME-L has no cyclic-wrap helper; chunked decode covers all sizes.
            return samel::decode_chunked(d, lat, chunk, ovl);
        };
    } else {
        chunk_ = 8; ovl_ = 2;
        auto& dit = *pipe_models_->dit_small;
        dit_fwd_ = [&dit](const mx::array& x, const mx::array& t,
                          const mx::array& c, const mx::array& g,
                          const std::optional<mx::array>& /*bending*/) {
            return dit(x, t, c, g);
        };
        auto& d = *pipe_models_->sames_decoder;
        codec_decode_ = [&d](const mx::array& lat, int chunk, int ovl, bool cyclic) {
            const int T = lat.shape()[2], kernel = chunk + 2 * ovl;
            if (cyclic && T > 2 * CYCLIC_PAD) return cyclic_decode(d, lat, chunk, ovl);
            return (T > kernel) ? sames::decode_chunked(d, lat, chunk, ovl) : d(lat);
        };
    }
    pipe_ = std::make_unique<stream::StreamPipeline>(
        dit_fwd_, gen_T_, cfg_.steps, cfg_.depth, cfg_.dtype);

    // Warm up window 0 so the first audio isn't a cold start.
    float A;
    { std::lock_guard<std::mutex> lk(ctrl_mutex_); A = morph_amount_; }
    if (cfg_.drift) {
        // First render is t2a: drift_prev_latent_ is unset, so submit_drift() uses
        // sigma=1 (pure noise, full trajectory) with no source_latent.
        submit_drift();
        for (int i = 0; i < cfg_.steps + cfg_.depth + 2; ++i) {
            auto lat = pipe_->tick();
            if (lat.has_value()) {
                drift_prev_latent_ = *lat;
                auto audio = decode_crop(*lat);
                normalize_peak(audio, 0.97f);
                ring_.write_loop(audio);
                {
                    std::lock_guard<std::mutex> lk(ctrl_mutex_);
                    loop_peaks_ = compute_peaks(audio, kLoopPeaksN);
                }
                break;
            }
        }
    } else if (cfg_.loop) {
        submit_loop();
        for (int i = 0; i < cfg_.steps + cfg_.depth + 2; ++i) {
            auto lat = pipe_->tick();
            if (lat.has_value()) {
                auto audio = decode_crop(*lat);
                normalize_peak(audio, 0.97f);
                ring_.write_loop(audio);
                {
                    std::lock_guard<std::mutex> lk(ctrl_mutex_);
                    loop_peaks_ = compute_peaks(audio, kLoopPeaksN);
                    loop_gate_.complete();
                }
                break;
            }
        }
    } else if (scanning_) {
        // Playthrough: window 0 is a clean img2img of source[0:] at sigma(Amount).
        apply_scan_controls();                       // re-encode prompt (if set) + velocity
        mx::array src0 = encode_window_latent(0 - crop_start_);   // interior starts at source 0
        if (logic::should_submit_morph(A)) {
            submit_window(src0, logic::amount_to_sigma(A));
            for (int i = 0; i < cfg_.steps + cfg_.depth + 2; ++i) {
                auto lat = pipe_->tick();
                if (lat.has_value()) { cur_latent_ = *lat; break; }
            }
        } else {
            cur_latent_ = src0;
        }
        if (cur_latent_.has_value()) ring_.write_loop(decode_crop(*cur_latent_));  // initial fill
        // window 1 is built one-ahead by scan_tick's look-ahead (next_pending_ false).
    } else {
        if (logic::should_submit_morph(A)) {
            submit_morph();
            for (int i = 0; i < cfg_.steps + cfg_.depth + 2; ++i) {
                auto lat = pipe_->tick();
                if (lat.has_value()) {
                    last_latent_ = *lat;
                    ring_.write_loop(decode_crop(*lat));
                    break;
                }
            }
        } else {
            last_latent_ = *init_latents_;
            morph_zero_active_ = true;
            ring_.write_loop(decode_crop(*init_latents_));
        }
    }
    ready_.store(true);
}

void StreamGenerator::encode_prompt(const std::string& text) {
    // Trim to decide whether a real style prompt is present (enables CFG).
    std::string trimmed = text;
    size_t b = trimmed.find_first_not_of(" \t\n\r");
    if (b == std::string::npos) trimmed.clear();
    else trimmed = trimmed.substr(b, trimmed.find_last_not_of(" \t\n\r") - b + 1);
    prompt_active_ = !trimmed.empty();

    auto encode_one = [&](const std::string& t) {
        auto enc = pipe_models_->t5.encode({t}, 256);
        mx::array embeds = mx::astype(enc.first, cfg_.dtype);
        mx::array ep = apply_prompt_padding(
            embeds, enc.second, mx::astype(pipe_models_->conditioner.padding_embedding, cfg_.dtype));
        return mx::concatenate({ep, *secs_e_}, 1);              // [1,257,768]
    };
    cross_ = encode_one(trimmed);
    gcond_ = mx::reshape(*secs_e_, {secs_e_->shape()[0], dit_sm::COND_TOKEN_DIM});  // [1,768]
    // Null (empty-prompt) conditioning is the CFG uncond branch. Encode once;
    // reused every tick while the prompt is active.
    if (prompt_active_) {
        neg_cross_ = encode_one("");
        mx::eval(*cross_, *gcond_, *neg_cross_);
    } else {
        neg_cross_.reset();
        mx::eval(*cross_, *gcond_);
    }
}

// LINEAR encode of the generated window source[gen_start, gen_start+gen_samples)
// (out-of-range -> silence). Used by the playthrough: gen_start = the chunk's
// interior start MINUS the leading margin, so SA3's intro/outro fade lands in the
// margins (which the playhead never decodes).
mx::array StreamGenerator::encode_window_latent(long gen_start) {
    const int ch = (int)src_.size();
    const int src_n = ch ? (int)src_[0].size() : 0;
    const int gen_samples = gen_T_ * orch::SAMPLES_PER_LATENT;
    const bool quality = (cfg_.family == orch::Family::Medium);
    std::vector<float> planar((size_t)ch * gen_samples, 0.0f);
    for (int c = 0; c < ch; ++c)
        for (int i = 0; i < gen_samples; ++i) {
            long s = gen_start + i;
            planar[(size_t)c * gen_samples + i] =
                (s >= 0 && s < src_n) ? src_[c][(size_t)s] : 0.0f;
        }
    mx::array extended(planar.data(), mx::Shape{1, ch, gen_samples}, mx::float32);
    mx::array patches = patch_audio(extended, 256);
    mx::array lat = mx::astype(quality
        ? (*pipe_models_->samel_encoder)(patches)
        : (*pipe_models_->sames_encoder)(patches), cfg_.dtype);
    mx::eval(lat);
    return lat;
}

// Static-loop encode: tile the source loop across the generated length (margins are
// a musically-continuous continuation of the loop). Sets init_latents_.
void StreamGenerator::encode_window(long start) {
    const int ch = (int)src_.size();
    const int src_n = ch ? (int)src_[0].size() : 0;
    const int gen_samples = gen_T_ * orch::SAMPLES_PER_LATENT;
    const bool quality = (cfg_.family == orch::Family::Medium);
    std::vector<float> planar((size_t)ch * gen_samples, 0.0f);
    for (int c = 0; c < ch; ++c)
        for (int i = 0; i < gen_samples; ++i) {
            long idx = ((long)i - crop_start_) % loop_samples_;
            if (idx < 0) idx += loop_samples_;
            long s = start + idx;
            planar[(size_t)c * gen_samples + i] =
                (s >= 0 && s < src_n) ? src_[c][(size_t)s] : 0.0f;
        }
    mx::array extended(planar.data(), mx::Shape{1, ch, gen_samples}, mx::float32);
    mx::array patches = patch_audio(extended, 256);
    init_latents_ = mx::astype(quality
        ? (*pipe_models_->samel_encoder)(patches)
        : (*pipe_models_->sames_encoder)(patches), cfg_.dtype);
    mx::eval(*init_latents_);
}

void StreamGenerator::submit_morph() {
    float amount, vs; bool has_vs; bool evolve;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        amount = morph_amount_;
        has_vs = velocity_scale_.has_value(); vs = has_vs ? *velocity_scale_ : 1.0f;
        evolve = evolve_;
    }
    if (!logic::should_submit_morph(amount)) return;
    const uint64_t seed = logic::morph_seed(evolve, cfg_.seed_base, seed_);

    // Short-loop morph = clean img2img of the loop at sigma(Amount): Amount=0 ~ the
    // original loop, Amount=1 ~ strongly styled toward the prompt. Same coherent path
    // as the playthrough (no x0-target lerp / no sde source-blend — SA3 can't re-cohere
    // those). Steady controls -> identical latent -> MSE-skip keeps the loop coherent.
    stream::SlotRequest req{
        *cross_, *gcond_, seed, logic::amount_to_sigma(amount), *init_latents_};
    if (has_vs) req.velocity_scale = stream::CurveValue{vs};      // Motion (per-step v-scale, coherent)
    if (prompt_active_ && neg_cross_.has_value()) {
        req.cfg = cfg_styled_;
        req.apg = cfg_.apg;
        req.rcfg_mode = "full";
        req.neg_cross_attn = *neg_cross_;
    }
    pipe_->submit(req);
}

// Drift loop: the previous render's finished latent (if any) becomes this render's
// a2a source_latent at drift_sigma_ ("how far each new loop departs from the last").
// The very first render (drift_prev_latent_ unset) is t2a: no source_latent, sigma=1
// (pure noise, full trajectory) — same as Python's SteerableLooper first render.
void StreamGenerator::submit_drift() {
    float sigma, vs; bool has_vs;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        sigma = drift_sigma_;
        has_vs = velocity_scale_.has_value(); vs = has_vs ? *velocity_scale_ : 1.0f;
    }
    seed_ += 1;   // drift always evolves (no fixed-seed/coherent mode)
    const float denoise = drift_prev_latent_.has_value() ? sigma : 1.0f;

    stream::SlotRequest req{*cross_, *gcond_, seed_, denoise, drift_prev_latent_};
    if (has_vs) req.velocity_scale = stream::CurveValue{vs};
    if (prompt_active_ && neg_cross_.has_value()) {
        req.cfg = cfg_styled_;
        req.apg = cfg_.apg;
        req.rcfg_mode = "full";
        req.neg_cross_attn = *neg_cross_;
    }
    pipe_->submit(req);
}

void StreamGenerator::submit_loop() {
    uint64_t seed = 0;
    float vs = 1.0f;
    float cfg = 1.0f;
    bool has_vs = false;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        if (!loop_gate_.begin(seed)) return;
        has_vs = velocity_scale_.has_value();
        if (has_vs) vs = *velocity_scale_;
        cfg = cfg_styled_;
    }

    stream::SlotRequest req{*cross_, *gcond_, seed, 1.0f, std::nullopt};
    if (has_vs) req.velocity_scale = stream::CurveValue{vs};
    if (prompt_active_ && neg_cross_.has_value()) {
        req.cfg = cfg;
        req.apg = cfg_.apg;
        req.rcfg_mode = "full";
        req.neg_cross_attn = *neg_cross_;
    }
    pipe_->submit(req);
}

void StreamGenerator::apply_shared_curves() {
    float vs; bool has_vs; std::optional<std::string> np;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        has_vs = velocity_scale_.has_value(); vs = has_vs ? *velocity_scale_ : 1.0f;
        np = new_prompt_; new_prompt_.reset();
    }
    // Re-encode the prompt on this worker thread (the ring keeps playing). Amount is
    // baked into each window's init sigma at submit (per-request), not a shared curve.
    if (np.has_value()) encode_prompt(*np);
    if (has_vs) pipe_->set_shared_curve("velocity_scale", stream::CurveValue{vs});
    else        pipe_->clear_shared_curve("velocity_scale");
    apply_pending_bending();
}

// Forwards set_bending_scale() calls (made from any thread) to pipe_ on the
// worker thread, where MLX arrays may be constructed/eval'd.
void StreamGenerator::apply_pending_bending() {
    std::array<std::optional<float>, 5> pending;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        pending = pending_bending_;
        pending_bending_.fill(std::nullopt);
    }
    for (int i = 0; i < 5; ++i) {
        if (pending[static_cast<size_t>(i)].has_value()) {
            pipe_->set_bending_scale(i, *pending[static_cast<size_t>(i)]);
            bending_changed_ = true;
        }
    }
}

// ── decode + interior crop -> planar [ch][loop_samples] ──────────────
std::vector<std::vector<float>> StreamGenerator::decode_crop(const mx::array& lat) {
    mx::array latf = mx::astype(lat, mx::float32);
    // Cyclic wrap only when there's no interior-window crop (crop_start_==0).
    const bool use_cyclic = (crop_start_ == 0 && cfg_.cyclic);
    mx::array patches = codec_decode_(latf, chunk_, ovl_, use_cyclic);
    mx::array audio = sa3::patched_decode(patches, 256, 2);     // [1, 2, gen*4096]
    audio = samel::to_row_contiguous(mx::astype(audio, mx::float32));
    mx::eval(audio);
    const int ch = audio.shape()[1];
    const int total = audio.shape()[2];
    const float* d = audio.data<float>();   // [1, ch, total] row-major
    const int s = crop_start_;
    const int n = std::min(loop_samples_, total - s);
    std::vector<std::vector<float>> out(ch, std::vector<float>(std::max(0, n)));
    for (int c = 0; c < ch; ++c) {
        for (int i = 0; i < n; ++i) out[c][i] = d[(size_t)c * total + (s + i)];
    }
    return out;
}

// ── the loop ─────────────────────────────────────────────────────────
void StreamGenerator::run() {
    try {
        setup();
        while (running_.load()) {
            if      (cfg_.loop)  loop_tick();
            else if (cfg_.drift) drift_tick();
            else if (scanning_)  scan_tick();
            else                 static_tick();
        }
    } catch (const std::exception& e) {
        // e.g. a model safetensors file is missing/unreadable. Without this catch
        // the exception escapes the thread function -> std::terminate -> SIGABRT,
        // crashing the whole app instead of surfacing a load error.
        last_error_ = e.what();
        running_.store(false);
    }
}

// One iteration of the looping morph (short source == one window, repeated). Uses
// the banked-target morph (Amount = x0_target_strength).
void StreamGenerator::static_tick() {
    apply_shared_curves();
    float amount;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        amount = morph_amount_;
    }
    if (!logic::should_submit_morph(amount)) {
        pipe_->clear();
        if (!morph_zero_active_) {
            last_latent_ = *init_latents_;
            ring_.write_loop(decode_crop(*init_latents_));
            morph_zero_active_ = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return;
    }
    morph_zero_active_ = false;
    while (pipe_->num_active() + pipe_->queue_size() < pipe_->depth()) submit_morph();

    auto t0 = std::chrono::steady_clock::now();
    auto lat = pipe_->tick();
    double tick_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    double dec_ms = 0.0;
    bool did_decode = false;
    if (lat.has_value()) {
        bool skip = false;
        if (last_latent_.has_value() && cfg_.mse_skip > 0.0f && !bending_changed_) {
            mx::array diff = *lat - *last_latent_;
            mx::array mse = mx::mean(diff * diff);
            mx::eval(mse);
            skip = mse.item<float>() < cfg_.mse_skip;
        }
        bending_changed_ = false;
        last_latent_ = *lat;
        if (!skip) {
            auto t1 = std::chrono::steady_clock::now();
            ring_.write_loop(decode_crop(*lat));
            dec_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t1).count();
            did_decode = true;
        }
    }

    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    stats_.ticks += 1;
    stats_.tick_ms = tick_ms;
    stats_.full_samples = 0;   // not scanning
    if (lat.has_value()) {
        stats_.completions += 1;
        if (did_decode) { stats_.decodes += 1; stats_.decode_ms = dec_ms; }
        else            { stats_.skips += 1; }
    }
}

// One iteration of the self-generating drift/feedback loop: keep the (depth=1)
// pipeline fed with submit_drift(), tick, and on each finished latent decode +
// crossfade it into the ring, then chain it as the next render's a2a source. Every
// render is meaningfully new (no MSE-skip).
void StreamGenerator::drift_tick() {
    apply_shared_curves();
    float amount;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        amount = drift_sigma_;
    }
    while (pipe_->num_active() + pipe_->queue_size() < pipe_->depth()
           && logic::should_submit_drift(drift_prev_latent_.has_value(), amount)) {
        submit_drift();
    }
    if (pipe_->num_active() + pipe_->queue_size() == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto lat = pipe_->tick();
    double tick_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    double dec_ms = 0.0;
    bool did_decode = false;
    std::vector<float> peaks;
    if (lat.has_value()) {
        auto t1 = std::chrono::steady_clock::now();
        auto audio = decode_crop(*lat);
        normalize_peak(audio, 0.97f);   // match Python's render-time safety clamp
        ring_.write_loop(audio);
        peaks = compute_peaks(audio, kLoopPeaksN);
        dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t1).count();
        did_decode = true;
        drift_prev_latent_ = *lat;
    }

    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    stats_.ticks += 1;
    stats_.tick_ms = tick_ms;
    stats_.full_samples = 0;   // not scanning
    if (lat.has_value()) {
        stats_.completions += 1;
        if (did_decode) {
            stats_.decodes += 1;
            stats_.decode_ms = dec_ms;
            loop_peaks_ = std::move(peaks);
        }
    }
}

void StreamGenerator::loop_tick() {
    bool active;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        active = loop_gate_.active();
    }
    if (!active) apply_shared_curves();
    submit_loop();

    if (pipe_->num_active() + pipe_->queue_size() == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto lat = pipe_->tick();
    const double tick_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    double dec_ms = 0.0;
    std::vector<float> peaks;
    if (lat.has_value()) {
        auto t1 = std::chrono::steady_clock::now();
        auto audio = decode_crop(*lat);
        normalize_peak(audio, 0.97f);
        ring_.write_loop(audio);
        peaks = compute_peaks(audio, kLoopPeaksN);
        dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t1).count();
    }

    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    stats_.ticks += 1;
    stats_.tick_ms = tick_ms;
    stats_.full_samples = 0;
    if (lat.has_value()) {
        loop_gate_.complete();
        loop_peaks_ = std::move(peaks);
        stats_.completions += 1;
        stats_.decodes += 1;
        stats_.decode_ms = dec_ms;
    }
}

// ── forward-streaming playthrough: streaming img2img ─────────────────
// Each window is a clean img2img generation at sigma(Amount); Amount/Style
// are baked per-window at submit (per-window latency). Motion (velocity) is a 1-tick
// per-step v-scale and stays a shared curve here.
// Returns true if a new prompt was applied this tick (so scan_tick can rebuild the
// already-committed next window instead of waiting a whole extra window for it).
bool StreamGenerator::apply_scan_controls() {
    bool has_vs, amount_changed; float vs; std::optional<std::string> np;
    {
        std::lock_guard<std::mutex> lk(ctrl_mutex_);
        has_vs = velocity_scale_.has_value(); vs = has_vs ? *velocity_scale_ : 1.0f;
        np = new_prompt_; new_prompt_.reset();
        amount_changed = amount_changed_;
        amount_changed_ = false;
    }
    // A Style change re-encodes the prompt; subsequently-built windows pick it up.
    if (np.has_value()) encode_prompt(*np);
    if (has_vs) pipe_->set_shared_curve("velocity_scale", stream::CurveValue{vs});
    else        pipe_->clear_shared_curve("velocity_scale");
    apply_pending_bending();
    return np.has_value() || amount_changed;
}

// Submit ONE clean windowed img2img generation: init-mix the source window to `sigma`,
// then a text-conditioned euler trajectory to completion (NO sde source-blend, NO
// x0-target morph). The FINISHED latent is decoded directly — never a mid-trajectory
// or lerped latent. This is SA3's native, coherent a2a path.
void StreamGenerator::submit_window(const mx::array& source, float sigma) {
    stream::SlotRequest req{*cross_, *gcond_, cfg_.seed_base, sigma, source};
    // Sampler: pingpong (sde curve = 1.0 -> re-noise toward the model's x0 with fresh
    // per-step noise, source term zeroes out) is SA3's trained rf_denoiser default and
    // what the offline remix path uses; euler is deterministic/smoother. Per-seed
    // deterministic either way. TEMP env SA3_PINGPONG to A/B; default pingpong.
    bool pingpong = true;
    if (const char* e = std::getenv("SA3_PINGPONG")) pingpong = (std::stoi(e) != 0);
    if (pingpong) req.sde_denoise_curve = stream::CurveValue{1.0f};
    if (prompt_active_ && neg_cross_.has_value()) {
        req.cfg = cfg_styled_;
        req.apg = cfg_.apg;
        req.rcfg_mode = "full";
        req.neg_cross_attn = *neg_cross_;
    }
    pipe_->submit(req);
}

// Decode a sub-window [off, off+win] (latent frames) with codec context, returning
// planar audio [ch][win*SAMPLES_PER_LATENT].
std::vector<std::vector<float>> StreamGenerator::decode_window(
        const mx::array& lat, int off_frames, int win_frames) {
    const int C = lat.shape()[1], T = lat.shape()[2];
    const int ctx = chunk_ + 2 * ovl_;
    const int lo = std::max(0, off_frames - ctx);
    const int hi = std::min(T, off_frames + win_frames + ctx);
    mx::array slice = mx::slice(mx::astype(lat, mx::float32), {0, 0, lo}, {1, C, hi});
    mx::array patches = codec_decode_(slice, chunk_, ovl_, /*cyclic=*/false);
    mx::array audio = sa3::patched_decode(patches, 256, 2);
    audio = samel::to_row_contiguous(mx::astype(audio, mx::float32));
    mx::eval(audio);
    const int ch = audio.shape()[1];
    const int total = audio.shape()[2];
    const float* d = audio.data<float>();
    const int s = (off_frames - lo) * orch::SAMPLES_PER_LATENT;
    const int n = std::min(win_frames * orch::SAMPLES_PER_LATENT, total - s);
    std::vector<std::vector<float>> out(ch, std::vector<float>(std::max(0, n)));
    for (int c = 0; c < ch; ++c)
        for (int i = 0; i < n; ++i) out[c][i] = d[(size_t)c * total + (s + i)];
    return out;
}

void StreamGenerator::scan_tick() {
    const bool prompt_changed = apply_scan_controls();

    // A Style change makes the already-committed next window stale (it was built one
    // window ahead with the OLD prompt). Unless we've already started crossfading into
    // it, drop it and let the look-ahead rebuild it with the new prompt THIS tick — so
    // a style change lands ~1 window out, not ~2. (The currently-playing window can't
    // change; that's the per-window-img2img floor — shrink Window to reduce it.)
    if (prompt_changed && next_pending_ && xfade_start_ < 0) {
        pipe_->clear();
        next_pending_ = false;
        next_latent_.reset();
    }

    const int  SPL = orch::SAMPLES_PER_LATENT;
    const int  lead = SPL * 2;                                          // ~2 frames ahead
    const int  margin_f = crop_start_ / SPL;                           // intro/outro frames skipped
    const int  interior_f = std::max(2, loop_samples_ / SPL);         // playable interior frames
    // Crossfade overlap; <=0.4*interior so non-transition time remains. cur & next
    // decode the SAME source samples in their INTERIORS (frame-aligned) -> a clean
    // blend, never SA3's intro/outro fade.
    const int  win_f = std::max(2, std::min((int)(3.0 * orch::SAMPLE_RATE) / SPL,
                                            (int)(interior_f * 0.4)));
    const int  hop_f = std::max(1, interior_f - win_f);               // interior advance per chunk
    const long hop = (long)hop_f * SPL;
    const long xfade_dur = (long)(0.6 * orch::SAMPLE_RATE);
    const long ph = ring_.total_read();
    const long base = last_boundary_pos_;
    float A;
    { std::lock_guard<std::mutex> lk(ctrl_mutex_); A = morph_amount_; }

    // LOOK-AHEAD: generate the NEXT window's img2img one chunk ahead. Its generation
    // window starts a leading margin BEFORE its interior (so SA3's intro fade lands in
    // the margin the playhead never decodes), hence encode_window_latent(start-margin).
    // Amount is baked into this window's init sigma at submit time (per-window latency).
    if (!next_pending_) {
        long ns = scan_start_ + hop;
        if (ns + loop_samples_ > (long)src_[0].size()) ns = 0;
        next_scan_ = ns;
        next_base_ = base + hop;
        mx::array nsrc = encode_window_latent(ns - crop_start_);
        pipe_->clear();
        if (logic::should_submit_morph(A)) {
            submit_window(nsrc, logic::amount_to_sigma(A));
            next_latent_.reset();
            next_pending_ = true;
        } else {
            next_latent_ = nsrc;
            next_pending_ = true;
        }
        xfade_start_ = -1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto lat = pipe_->tick();
    double tick_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (lat.has_value() && !next_latent_.has_value()) next_latent_ = *lat;   // next window done

    // Crossfade to the next window once the playhead enters the overlap AND the next
    // window has finished generating (it has, with ~hop of lead time).
    const bool blending = ((ph + lead) - base >= hop) && next_latent_.has_value();
    if (blending && xfade_start_ < 0) xfade_start_ = ph;

    // Frame-aligned INTERIOR position; the latent offset adds the leading margin so the
    // playhead reads the window interior, never the intro/outro fade. cur & next round
    // to the SAME frame and write to the SAME position -> no cancellation.
    const long pos_f = std::max(0L, std::min((long)interior_f,
        (long)(((ph + lead) - base + SPL / 2) / SPL)));
    const int  off_cur_f = margin_f + (int)pos_f;
    const long write_pos = base + pos_f * SPL;

    double dec_ms = 0.0;
    if (cur_latent_.has_value()) {
        auto t1 = std::chrono::steady_clock::now();
        // Output = the current window's FINISHED img2img latent, windowed at the playhead.
        std::vector<std::vector<float>> out = decode_window(*cur_latent_, off_cur_f, win_f);
        if (blending && xfade_start_ >= 0 && next_latent_.has_value()) {
            // EQUAL-POWER crossfade to the next window (identical source pos, also in
            // its interior: off_next = margin + (interior pos - hop)).
            const int off_next_f = margin_f + (int)std::max(0L, pos_f - hop_f);
            auto nx = decode_window(*next_latent_, off_next_f, win_f);
            const int ch = (int)out.size();
            for (int c = 0; c < ch; ++c) {
                const std::vector<float>& ns = nx[std::min(c, (int)nx.size() - 1)];
                const int m = std::min((int)out[c].size(), (int)ns.size());
                for (int k = 0; k < m; ++k) {
                    float r = (float)((write_pos + k) - xfade_start_) / (float)xfade_dur;
                    r = std::max(0.0f, std::min(1.0f, r));
                    out[c][k] = out[c][k] * std::cos(r * 1.57079633f) + ns[k] * std::sin(r * 1.57079633f);
                }
            }
        }
        ring_.write_forward(write_pos, out, /*xfade=*/256);
        dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t1).count();
    }

    // Promote next -> cur once the crossfade completes; the look-ahead block then
    // starts building the window AFTER next (next_pending_ cleared).
    if (blending && xfade_start_ >= 0 && ph >= xfade_start_ + xfade_dur) {
        cur_latent_ = next_latent_;
        last_boundary_pos_ = next_base_;
        scan_start_ = next_scan_;
        next_latent_.reset();
        next_pending_ = false;
        xfade_start_ = -1;
    }

    std::lock_guard<std::mutex> lk(ctrl_mutex_);
    stats_.ticks += 1;
    stats_.tick_ms = tick_ms;
    if (dec_ms > 0.0) { stats_.decode_ms = dec_ms; stats_.decodes += 1; }
    stats_.scan_start = scan_start_;
    stats_.chunk_base = last_boundary_pos_;
    stats_.window_samples = loop_samples_;
    stats_.full_samples = (long)src_[0].size();
    if (lat.has_value()) stats_.completions += 1;
}

}  // namespace rt
}  // namespace sa3
