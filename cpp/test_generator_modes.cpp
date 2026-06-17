#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "audio_ring.h"
#include "sa3_orchestrator.h"
#include "stream_generator.h"

using namespace sa3;

namespace {

int loop_len(float seconds) {
    int frames = std::max(2, static_cast<int>(std::ceil(
        seconds * orch::SAMPLE_RATE / orch::SAMPLES_PER_LATENT)));
    frames += frames % 2;
    return frames * orch::SAMPLES_PER_LATENT;
}

bool wait_completions(rt::StreamGenerator& gen, long target, double timeout_s = 60.0) {
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::duration<double>(timeout_s);
    while (std::chrono::steady_clock::now() < deadline) {
        if (gen.stats().completions >= target) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9;
    double out = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        out = std::max(out, std::fabs(static_cast<double>(a[i] - b[i])));
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <models_dir>\n", argv[0]);
        return 2;
    }
    const std::string models = argv[1];
    bool ok = true;

    {
        const float seconds = 2.0f;
        const int L = loop_len(seconds);
        std::vector<std::vector<float>> source(2, std::vector<float>(L));
        for (int i = 0; i < L; ++i) {
            const float v = 0.1f * std::sin(
                2.0 * 3.141592653589793 * 220.0 * i / orch::SAMPLE_RATE);
            source[0][i] = v;
            source[1][i] = v;
        }
        rt::GenConfig cfg;
        cfg.family = orch::Family::Medium;
        cfg.seconds = seconds;
        cfg.steps = 2;
        cfg.depth = 1;
        cfg.amount = 0.0f;
        cfg.prompt = "TrackType: Music, VocalType: Instrumental. warm drone.";
        cfg.cfg_styled = 4.0f;
        rt::AudioRing ring(L, 2, 0, 0);
        rt::StreamGenerator gen(ring, models, source, cfg);
        gen.start();
        const bool ready = gen.wait_ready(180.0);
        std::vector<std::vector<float>> audio(2, std::vector<float>(L));
        if (ready) ring.read(L, audio);
        bool finite = ready && ring.has_audio() && gen.stats().completions == 0;
        for (const auto& ch : audio)
            for (float v : ch) finite = finite && std::isfinite(v);
        gen.set_bending_scale(0, 1.5f);
        gen.set_amount(0.3f);
        const bool bend_rendered = wait_completions(gen, 1);
        std::printf("Morph zero bypass + Bend: %s\n",
                    (finite && bend_rendered) ? "PASS" : "FAIL");
        ok = ok && finite && bend_rendered;
        gen.stop();
    }

    {
        const float seconds = 2.0f;
        const int L = loop_len(seconds);
        rt::GenConfig cfg;
        cfg.family = orch::Family::Medium;
        cfg.seconds = seconds;
        cfg.steps = 2;
        cfg.depth = 1;
        cfg.drift = true;
        cfg.drift_sigma = 0.0f;
        cfg.prompt = "TrackType: Music, VocalType: Instrumental. dark drone.";
        rt::AudioRing ring(L, 2, 0, 0);
        rt::StreamGenerator gen(ring, models, {}, cfg);
        gen.start();
        const bool ready = gen.wait_ready(180.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const bool held = ready && gen.stats().completions == 0;
        gen.set_bending_scale(1, 1.5f);
        gen.set_drift(0.3f);
        const bool advanced = wait_completions(gen, 1);
        std::printf("Drift zero hold + Bend: %s\n",
                    (held && advanced) ? "PASS" : "FAIL");
        ok = ok && held && advanced;
        gen.stop();
    }

    {
        const float seconds = 2.0f;
        const int L = loop_len(seconds);
        rt::GenConfig cfg;
        cfg.family = orch::Family::Medium;
        cfg.seconds = seconds;
        cfg.steps = 2;
        cfg.depth = 1;
        cfg.loop = true;
        cfg.prompt = "TrackType: Music, VocalType: Instrumental. steady drone.";
        rt::AudioRing ring(L, 2, 0, 0);
        rt::StreamGenerator gen(ring, models, {}, cfg);
        gen.start();
        const bool ready = gen.wait_ready(180.0);
        const auto neutral = gen.get_loop_peaks();

        gen.set_bending_scale(0, 2.0f);
        const bool bent_done = wait_completions(gen, 1);
        const auto bent = gen.get_loop_peaks();

        gen.set_bending_scale(0, 1.0f);
        const bool neutral_done = wait_completions(gen, 2);
        const auto neutral_again = gen.get_loop_peaks();

        gen.new_noise();
        const bool noise_done = wait_completions(gen, 3);
        const auto noise = gen.get_loop_peaks();

        const double neutral_diff = max_diff(neutral, neutral_again);
        const double noise_diff = max_diff(neutral, noise);
        const bool bent_changed = max_diff(neutral, bent) > 1e-6;
        const bool deterministic = neutral_diff < 1e-6;
        const bool noise_changed = noise_diff > 1e-6;
        const bool pass = ready && bent_done && neutral_done && noise_done
            && bent_changed && deterministic && noise_changed;
        std::printf(
            "Loop: bent=%s neutral rerender=%s neutral diff=%.8f "
            "new noise=%s noise diff=%.8f\n",
            bent_changed ? "yes" : "no", deterministic ? "yes" : "no",
            neutral_diff, noise_changed ? "yes" : "no", noise_diff);
        std::puts(pass ? "PASS" : "FAIL");
        ok = ok && pass;
        gen.stop();
    }

    return ok ? 0 : 1;
}
