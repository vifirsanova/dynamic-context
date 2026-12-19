#include "policy.hpp"
#include <cassert>
#include <iostream>
int main() {
    assert((choose_evictions(10, 2, .5, "oldest", 1) == std::vector<int>{2,3,4,5}));
    assert((choose_evictions(10, 2, .5, "newest", 1) == std::vector<int>{6,7,8,9}));
    auto a = choose_evictions(10, 2, .5, "random", 42);
    assert(a == choose_evictions(10, 2, .5, "random", 42));
    assert(a.size() == 4 && a.front() >= 2 && a.back() < 10);
    assert(choose_evictions(10, 2, 0, "random", 0).empty());
    bool caught = false; try { choose_evictions(2, 3, 1, "random", 0); } catch (...) { caught = true; } assert(caught);
    caught = false; try { choose_evictions(2, 0, 1, "unknown", 0); } catch (...) { caught = true; } assert(caught);
    std::cout << "policy tests passed\n";
}
