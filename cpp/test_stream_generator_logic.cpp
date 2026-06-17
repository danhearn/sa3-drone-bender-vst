#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "stream_generator_logic.h"

using namespace sa3::rt;

int main() {
    assert(logic::amount_to_sigma(0.0f) == 0.0f);
    assert(std::fabs(logic::amount_to_sigma(0.37f) - 0.37f) < 1e-7f);
    assert(logic::amount_to_sigma(1.0f) == 1.0f);
    assert(logic::amount_to_sigma(-1.0f) == 0.0f);
    assert(logic::amount_to_sigma(2.0f) == 1.0f);

    // Zero Amount bypasses diffusion even when CFG is active; no zero-sigma
    // request is admitted, so the source reconstruction path remains finite.
    assert(!logic::should_submit_morph(0.0f));
    assert(logic::should_submit_morph(0.01f));

    uint64_t evolving = 1000;
    assert(logic::morph_seed(false, 1000, evolving) == 1000);
    assert(evolving == 1000);
    assert(logic::morph_seed(true, 1000, evolving) == 1001);
    assert(logic::morph_seed(true, 1000, evolving) == 1002);

    assert(logic::should_submit_drift(false, 0.0f));
    assert(!logic::should_submit_drift(true, 0.0f));
    assert(logic::should_submit_drift(true, 0.35f));

    logic::DirtyRenderGate gate(1000);
    uint64_t seed = 0;
    assert(gate.begin(seed) && seed == 1000);
    gate.mark_dirty();
    gate.mark_dirty();
    assert(!gate.begin(seed));
    gate.complete();
    assert(gate.begin(seed) && seed == 1000);
    gate.complete();
    assert(!gate.begin(seed));
    gate.new_noise();
    assert(gate.begin(seed) && seed == 1001);

    std::puts("stream generator logic: PASS");
    return 0;
}
