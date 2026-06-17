#pragma once

#include <algorithm>
#include <cstdint>

namespace sa3::rt::logic {

inline float amount_to_sigma(float amount) {
    return std::clamp(amount, 0.0f, 1.0f);
}

inline bool should_submit_morph(float amount) {
    return amount_to_sigma(amount) > 0.0f;
}

inline uint64_t morph_seed(bool drift, uint64_t seed_base, uint64_t& evolving_seed) {
    if (!drift) return seed_base;
    return ++evolving_seed;
}

inline bool should_submit_drift(bool has_previous, float amount) {
    return !has_previous || amount_to_sigma(amount) > 0.0f;
}

class DirtyRenderGate {
public:
    explicit DirtyRenderGate(uint64_t seed) : seed_(seed) {}

    void mark_dirty() { dirty_ = true; }
    void new_noise() { ++seed_; dirty_ = true; }

    bool begin(uint64_t& seed) {
        if (active_ || !dirty_) return false;
        active_ = true;
        dirty_ = false;
        seed = seed_;
        return true;
    }

    void complete() { active_ = false; }
    bool dirty() const { return dirty_; }
    bool active() const { return active_; }
    uint64_t seed() const { return seed_; }

private:
    uint64_t seed_;
    bool dirty_ = true;
    bool active_ = false;
};

}  // namespace sa3::rt::logic
