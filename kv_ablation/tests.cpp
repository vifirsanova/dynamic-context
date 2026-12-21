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

    const std::vector<int64_t> retained={0,1,2,3,4,5};
    std::mt19937 rng_oldest(7), rng_newest(7), rng_random_a(42), rng_random_b(42);
    assert(choose_online_victim(retained,1,"oldest",rng_oldest)==1);
    assert(choose_online_victim(retained,1,"fifo",rng_oldest)==1);
    assert(choose_online_victim(retained,0,"sliding_window",rng_oldest)==0);
    assert(choose_online_victim(retained,2,"streamingllm",rng_oldest)==2);
    assert(choose_online_victim(retained,0,"newest",rng_newest)==5);
    assert(choose_online_victim(retained,1,"random",rng_random_a)==choose_online_victim(retained,1,"random",rng_random_b));
    assert(choose_online_victim(std::vector<int64_t>{0,1},2,"oldest",rng_oldest)==-1);
    caught = false; try { choose_online_victim(retained,1,"sliding_window",rng_oldest); } catch (...) { caught=true; } assert(caught);
    caught = false; try { choose_online_victim(retained,0,"streamingllm",rng_oldest); } catch (...) { caught=true; } assert(caught);
    std::cout << "policy tests passed\n";
}
