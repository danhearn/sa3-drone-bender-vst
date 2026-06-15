// Diagnostic: call orch::load_pipeline(Family::Medium) with real safetensors
// paths and print the exception (if any), then exercise StreamGenerator end to
// end with a BAD models dir to confirm a missing-file error is reported via
// wait_ready()/last_error() instead of crashing the process.
#include <iostream>
#include <string>
#include <vector>

#include <mlx/mlx.h>
#include "audio_ring.h"
#include "sa3_orchestrator.h"
#include "stream_generator.h"

namespace mx = mlx::core;
using namespace sa3;

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : ".";
    auto p = [&](const char* n) { return dir + "/" + n; };

    try {
        auto pipe = orch::load_pipeline(
            p("t5gemma_f16.safetensors"), p("dit_medium_f16.safetensors"),
            p("same_l_encoder_f32.safetensors"), p("same_l_decoder_f32.safetensors"),
            orch::Family::Medium, mx::float16);
        std::cout << "load_pipeline(Medium, " << dir << ") OK\n";
    } catch (const std::exception& e) {
        std::cout << "EXCEPTION: " << e.what() << "\n";
    }

    // StreamGenerator end-to-end with a deliberately bad models dir: must not
    // crash the process, and wait_ready() must return false promptly with
    // last_error() populated.
    {
        std::vector<std::vector<float>> source(2, std::vector<float>(2 * orch::SAMPLE_RATE, 0.0f));
        rt::GenConfig cfg;
        cfg.family = orch::Family::Medium;
        rt::AudioRing ring(orch::SAMPLE_RATE * 8, 2, 2048, 0);
        rt::StreamGenerator gen(ring, "/nonexistent/models/dir", source, cfg);
        gen.start();
        bool ok = gen.wait_ready(30.0);
        std::cout << "wait_ready(bad dir) -> " << (ok ? "true" : "false") << "\n";
        std::cout << "last_error: " << gen.last_error() << "\n";
        gen.stop();
        std::cout << (ok ? "FAIL: expected failure\n" : "PASS: failed gracefully, no crash\n");
    }
    return 0;
}
