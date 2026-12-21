#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Positions [0, n) are candidates. The caller excludes the final two prompt
// positions to preserve the predecessor and decode the final token after eviction.
inline std::vector<int> choose_evictions(int n, int protect, double fraction,
                                         const std::string & policy, uint32_t seed) {
    if (n < 0 || protect < 0 || protect > n || !std::isfinite(fraction) || fraction < 0 || fraction > 1)
        throw std::invalid_argument("invalid eviction parameters");
    if (policy != "random" && policy != "oldest" && policy != "newest")
        throw std::invalid_argument("policy must be random, oldest, or newest");
    std::vector<int> positions(n - protect);
    std::iota(positions.begin(), positions.end(), protect);
    if (policy == "random") { std::mt19937 rng(seed); std::shuffle(positions.begin(), positions.end(), rng); }
    if (policy == "newest") std::reverse(positions.begin(), positions.end());
    positions.resize(static_cast<size_t>(std::floor(positions.size() * fraction)));
    std::sort(positions.begin(), positions.end());
    return positions;
}

// Select one retained logical position to evict immediately before writing the
// next token into a fixed-capacity cache. Positions are original model positions,
// not physical cell indices. -1 means the protection rules leave no legal victim.
inline int64_t choose_online_victim(const std::vector<int64_t> & retained,
                                    int protected_prefix,
                                    const std::string & policy,
                                    std::mt19937 & rng) {
    if (protected_prefix < 0) throw std::invalid_argument("protected_prefix must be nonnegative");
    if (policy != "random" && policy != "oldest" && policy != "fifo" && policy != "newest" &&
        policy != "sliding_window" && policy != "streamingllm")
        throw std::invalid_argument("unsupported online eviction policy: " + policy);
    if (policy == "sliding_window" && protected_prefix != 0)
        throw std::invalid_argument("sliding_window requires protected_prefix=0; use streamingllm for sink tokens");
    if (policy == "streamingllm" && protected_prefix == 0)
        throw std::invalid_argument("streamingllm requires protected_prefix>0");

    std::vector<int64_t> candidates;
    candidates.reserve(retained.size());
    for (auto pos : retained) {
        if (pos >= protected_prefix) candidates.push_back(pos);
    }
    if (candidates.empty()) return -1;

    if (policy == "random") {
        std::uniform_int_distribution<size_t> pick(0, candidates.size() - 1);
        return candidates[pick(rng)];
    }
    if (policy == "newest") {
        return *std::max_element(candidates.begin(), candidates.end());
    }
    // FIFO/oldest and sliding_window retain the newest eligible positions.
    // StreamingLLM does the same while the prefix filter preserves its sink tokens.
    return *std::min_element(candidates.begin(), candidates.end());
}
