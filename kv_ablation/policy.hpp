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
