#include "llama.h"
#include "policy.hpp"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using json = nlohmann::json;
using tokens = std::vector<llama_token>;

static tokens tokenize(const llama_vocab *v, const std::string &s, bool special) {
    int n = llama_tokenize(v, s.data(), static_cast<int32_t>(s.size()), nullptr, 0, special, false);
    if (n == INT32_MIN) throw std::runtime_error("tokenization overflow");
    tokens t(static_cast<size_t>(-n));
    n = llama_tokenize(v, s.data(), static_cast<int32_t>(s.size()), t.data(), static_cast<int32_t>(t.size()), special, false);
    if (n < 0) throw std::runtime_error("tokenization failed");
    t.resize(n); return t;
}
static tokens token_ids_from_json(const json &value, int vocabulary_size) {
    if (!value.is_array() || value.empty()) throw std::runtime_error("token-id input must be a nonempty array");
    tokens result;
    result.reserve(value.size());
    for (const auto &item : value) {
        if (!item.is_number_integer()) throw std::runtime_error("token-id input contains a non-integer");
        const int64_t id = item.get<int64_t>();
        if (id < 0 || id >= vocabulary_size || id > INT32_MAX)
            throw std::runtime_error("token-id input contains an id outside the model vocabulary");
        result.push_back(static_cast<llama_token>(id));
    }
    return result;
}
static json compact_token_config(json config, size_t prompt_count, size_t target_count) {
    if (config.contains("prompt_token_ids")) {
        config.erase("prompt_token_ids");
        config.erase("continuation_token_ids");
        config["prompt_token_count"] = prompt_count;
        config["continuation_token_count"] = target_count;
    }
    return config;
}
static void decode_one(llama_context *ctx, llama_token tok, llama_pos pos) {
    llama_seq_id id = 0; llama_seq_id *ids = &id; int32_t count = 1; int8_t logit = 1;
    llama_batch batch{}; batch.n_tokens = 1; batch.token = &tok; batch.pos = &pos;
    batch.n_seq_id = &count; batch.seq_id = &ids; batch.logits = &logit;
    if (llama_decode(ctx, batch) != 0) throw std::runtime_error("llama_decode failed");
}
struct Intervention { std::string kind; int layer; int head; int component; };
static json run(llama_context *ctx, const tokens &prompt, const tokens &target, const std::vector<int> &removed, int vocab, const Intervention & spec, bool apply, size_t prefill_batch) {
    llama_memory_clear(llama_get_memory(ctx), true);
    auto start = std::chrono::steady_clock::now();
    // Prefill contiguous prefix in bounded batches. The final prompt token must
    // still be decoded separately after intervention to refresh its logits.
    for (size_t i = 0; i + 1 < prompt.size();) {
        size_t n = std::min(prefill_batch, prompt.size()-1-i);
        auto batch = llama_batch_get_one(const_cast<llama_token *>(prompt.data()+i), static_cast<int32_t>(n));
        if (llama_decode(ctx,batch) != 0) throw std::runtime_error("prefix batch decode failed");
        i += n;
    }
    auto memory = llama_get_memory(ctx);
    if (!memory) throw std::runtime_error("model does not expose KV memory");
    llama_kv_zero_audit audit{};
    if (apply && spec.kind == "delete") {
        for (auto p : removed) if (!llama_memory_seq_rm(memory, 0, p, p + 1))
            throw std::runtime_error("backend cannot remove individual positions");
    } else if (apply && spec.kind == "zero") {
        if (!llama_kv_zero_selected(ctx, 0, removed.data(), removed.size(), spec.layer, spec.head, spec.component, &audit))
            throw std::runtime_error("zero intervention rejected or audit failed; context discarded");
    }
    decode_one(ctx, prompt.back(), static_cast<llama_pos>(prompt.size()-1));
    json per_token = json::array(); double total = 0;
    for (size_t i = 0; i < target.size(); ++i) {
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits) throw std::runtime_error("missing logits");
        float mx = *std::max_element(logits, logits + vocab);
        double sum = 0; for (int j = 0; j < vocab; ++j) sum += std::exp(double(logits[j])-mx);
        double nll = std::log(sum) + mx - logits[target[i]];
        if (!std::isfinite(nll)) throw std::runtime_error("non-finite NLL");
        total += nll; per_token.push_back(nll);
        if (i + 1 < target.size()) decode_one(ctx, target[i], static_cast<llama_pos>(prompt.size()+i));
    }
    auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return {{"nll_per_token",per_token},{"mean_nll",total/target.size()},
            {"perplexity",std::exp(total/target.size())},{"elapsed_seconds",elapsed},
            {"decode_calls",(prompt.size()-1+prefill_batch-1)/prefill_batch+1+(target.size()-1)},
            {"processed_tokens",prompt.size()+target.size()-1},
            {"processed_tokens_per_second_including_intervention",(prompt.size()+target.size()-1)/elapsed},
            {"zero_audit",{{"tensors",audit.tensors},{"selected_bytes",audit.selected_bytes},{"changed_bytes",audit.changed_bytes}}}};
}
static json run_fixed_budget(llama_context *ctx, const tokens &prompt, const tokens &target, int vocab,
                             size_t capacity, const std::string &policy, int protected_prefix, uint32_t seed) {
    if (!ctx || prompt.empty() || target.empty() || capacity == 0 || capacity > static_cast<size_t>(INT32_MAX))
        throw std::runtime_error("invalid fixed-budget run parameters");
    if (protected_prefix < 0 || static_cast<size_t>(protected_prefix) >= capacity)
        throw std::runtime_error("protected_prefix must be smaller than KV capacity");

    llama_memory_t memory = llama_get_memory(ctx);
    if (!memory) throw std::runtime_error("model does not expose KV memory");
    llama_kv_cache_info cache_info{};
    if (!llama_kv_cache_get_info(ctx, &cache_info)) throw std::runtime_error("model does not expose an ordinary dense KV cache");
    if (cache_info.capacity_cells != capacity || cache_info.n_streams != 1)
        throw std::runtime_error("allocated KV cache does not match requested fixed capacity / single-stream contract");
    llama_memory_clear(memory, true);
    if (!llama_kv_cache_get_info(ctx, &cache_info) || cache_info.live_cells != 0)
        throw std::runtime_error("KV cache was not empty before fixed-budget processing");

    const auto start = std::chrono::steady_clock::now();
    std::vector<int64_t> retained;
    retained.reserve(capacity);
    std::mt19937 rng(seed);
    size_t evictions = 0, peak_live = 0;

    auto process = [&](llama_token token, llama_pos pos) {
        if (retained.size() >= capacity) {
            const int64_t victim = choose_online_victim(retained, protected_prefix, policy, rng);
            if (victim < 0) throw std::runtime_error("full KV budget has no eligible eviction victim");
            if (!llama_memory_seq_rm(memory, 0, static_cast<llama_pos>(victim), static_cast<llama_pos>(victim + 1)))
                throw std::runtime_error("failed to free victim KV position before current write");
            auto it = std::find(retained.begin(), retained.end(), victim);
            if (it == retained.end()) throw std::runtime_error("eviction policy returned an unretained position");
            retained.erase(it);
            ++evictions;
        }
        if (retained.size() >= capacity) throw std::runtime_error("fixed KV capacity would be exceeded before current token write");
        llama_kv_cache_info before_write{};
        if (!llama_kv_cache_get_info(ctx, &before_write) || before_write.live_cells != retained.size())
            throw std::runtime_error("retained-position ledger disagrees with actual live KV cells before write");
        if (before_write.live_cells + 1 > capacity)
            throw std::runtime_error("current token would transiently exceed hard KV capacity");
        decode_one(ctx, token, pos);
        llama_kv_cache_info after_write{};
        if (!llama_kv_cache_get_info(ctx, &after_write) || after_write.live_cells != retained.size() + 1 || after_write.live_cells > capacity)
            throw std::runtime_error("actual live KV cells violated fixed-budget invariant after write");
        retained.push_back(pos);
        peak_live = std::max<size_t>(peak_live, after_write.live_cells);
    };

    // Stream every prompt token through the same fixed physical capacity. This is
    // intentionally single-token prefill so eviction occurs before each K/V write.
    for (size_t i = 0; i < prompt.size(); ++i) {
        process(prompt[i], static_cast<llama_pos>(i));
    }

    json per_token = json::array();
    double total = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) throw std::runtime_error("missing logits");
        const float mx = *std::max_element(logits, logits + vocab);
        double sum = 0.0;
        for (int j = 0; j < vocab; ++j) sum += std::exp(double(logits[j]) - mx);
        const double nll = std::log(sum) + mx - logits[target[i]];
        if (!std::isfinite(nll)) throw std::runtime_error("non-finite NLL");
        total += nll;
        per_token.push_back(nll);
        if (i + 1 < target.size()) {
            process(target[i], static_cast<llama_pos>(prompt.size() + i));
        }
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const size_t processed = prompt.size() + target.size() - 1;
    return {{"nll_per_token", per_token},
            {"mean_nll", total / target.size()},
            {"perplexity", std::exp(total / target.size())},
            {"elapsed_seconds", elapsed},
            {"decode_calls", processed},
            {"processed_tokens", processed},
            {"processed_tokens_per_second_including_intervention", processed / elapsed},
            {"kv_capacity_tokens", capacity},
            {"allocated_kv_cells", cache_info.capacity_cells},
            {"allocated_kv_bytes", cache_info.allocated_bytes},
            {"host_allocated_kv_bytes", cache_info.host_allocated_bytes},
            {"device_allocated_kv_bytes", cache_info.device_allocated_bytes},
            {"peak_live_kv_entries", peak_live},
            {"eviction_count", evictions}};
}

struct Runtime {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::string loaded_path, loaded_flash;
    int loaded_ctx=0, loaded_kv_capacity=0, loaded_threads=0, loaded_gpu=-1, loaded_ubatch=0;
    Runtime() { llama_backend_init(); }
    ~Runtime() { ctx.reset(); model.reset(); llama_backend_free(); }
    // A request may fail after changing part of the KV cache. Drop both context
    // and model before accepting another request on this persistent worker.
    void discard() noexcept {
        ctx.reset(); model.reset(); loaded_path.clear(); loaded_flash.clear();
        loaded_ctx=0; loaded_kv_capacity=0; loaded_threads=0; loaded_gpu=-1; loaded_ubatch=0;
    }
    void release_context() noexcept {
        ctx.reset(); loaded_flash.clear(); loaded_ctx=0; loaded_kv_capacity=0; loaded_threads=0; loaded_ubatch=0;
    }
    void ensure(const std::string &path, int size, int kv_capacity, int threads, int gpu, int ubatch, const std::string &flash) {
        const bool reload_model = !model || path != loaded_path || gpu != loaded_gpu;
        const bool rebuild_context = reload_model || !ctx || size != loaded_ctx || kv_capacity != loaded_kv_capacity ||
                                    threads != loaded_threads || ubatch != loaded_ubatch || flash != loaded_flash;
        if (!rebuild_context) return;
        ctx.reset();
        if (reload_model) {
            model.reset();
            if (gpu > 0 && !llama_supports_gpu_offload()) throw std::runtime_error("GPU offload requested but no offload backend is available");
            auto mp=llama_model_default_params(); mp.n_gpu_layers=gpu;
            model.reset(llama_model_load_from_file(path.c_str(),mp));
            if (!model) throw std::runtime_error("model load failed");
        }
        auto cp=llama_context_default_params();
        cp.n_ctx=size;
        cp.n_ctx_kv=kv_capacity;
        cp.n_threads=threads;
        cp.n_threads_batch=threads;
        cp.n_batch=std::min(size,128);
        cp.n_ubatch=ubatch;
        if(flash=="enabled") cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if(flash=="disabled") cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx.reset(llama_init_from_model(model.get(),cp));
        if(!ctx) { if(reload_model) model.reset(); throw std::runtime_error("context creation failed"); }
        loaded_path=path; loaded_ctx=size; loaded_kv_capacity=kv_capacity; loaded_threads=threads;
        loaded_gpu=gpu; loaded_ubatch=ubatch; loaded_flash=flash;
    }
};
static json execute(const json &c, Runtime &rt) {
    if (c.value("mode", std::string("run")) == "release_context") {
        rt.release_context();
        return {{"schema_version",3},{"config",c},{"released",true}};
    }
    const std::string modelpath = c.at("model");
    const bool has_prompt_ids = c.contains("prompt_token_ids");
    const bool has_target_ids = c.contains("continuation_token_ids");
    if (has_prompt_ids != has_target_ids) throw std::runtime_error("provide both prompt_token_ids and continuation_token_ids");
    std::string prompt_text, target_text;
    if (!has_prompt_ids) {
        if (!c.contains("prompt") || !c.at("prompt").is_string() ||
            !c.contains("continuation") || !c.at("continuation").is_string())
            throw std::runtime_error("run request requires string prompt/continuation or both token-id arrays");
        prompt_text = c.at("prompt").get<std::string>();
        target_text = c.at("continuation").get<std::string>();
    }
    const int ctx_size = c.value("context_size", 2048), threads = c.value("threads", 4), gpu = c.value("gpu_layers", 0);
    const int prefill_batch = c.value("prefill_batch", 1);
    const int protect = c.value("protected_prefix", 1);
    const uint32_t seed = c.value("seed", uint32_t(42));
    const std::string policy = c.value("policy", "random");
    const std::string study_mode = c.value("study_mode", "postfill_ablation");
    const std::string kind = c.value("intervention", "delete"), part = c.value("component", "kv");
    const int layer = c.value("layer", -1), head = c.value("head", -1);
    const std::string flash = c.value("flash_attention", "auto");
    if (flash != "auto" && flash != "enabled" && flash != "disabled") throw std::runtime_error("invalid flash_attention");
    if (ctx_size <= 0 || threads <= 0 || gpu < 0 || prefill_batch < 1 || prefill_batch > 128)
        throw std::runtime_error("invalid context_size, threads, gpu_layers or prefill_batch");

    if (study_mode == "fixed_budget_online") {
        if (prefill_batch != 1) throw std::runtime_error("fixed_budget_online currently requires prefill_batch=1");
        if (!c.contains("kv_capacity_tokens")) throw std::runtime_error("fixed_budget_online requires kv_capacity_tokens");
        const int kv_capacity = c.at("kv_capacity_tokens").get<int>();
        if (kv_capacity <= 0 || kv_capacity > ctx_size) throw std::runtime_error("kv_capacity_tokens must be in [1, context_size]");
        if (protect < 0 || protect >= kv_capacity) throw std::runtime_error("protected_prefix must be smaller than kv_capacity_tokens");
        if (policy != "random" && policy != "oldest" && policy != "fifo" && policy != "newest" &&
            policy != "sliding_window" && policy != "streamingllm")
            throw std::runtime_error("unsupported fixed-budget policy: " + policy);
        if (policy == "sliding_window" && protect != 0) throw std::runtime_error("sliding_window requires protected_prefix=0");
        if (policy == "streamingllm" && protect == 0) throw std::runtime_error("streamingllm requires protected_prefix>0");
        const std::string branch = c.value("fixed_budget_branch", "paired");
        const std::string phase = c.value("execution_phase", "run");
        if (branch != "paired" && branch != "full_cache" && branch != "fixed_budget")
            throw std::runtime_error("fixed_budget_branch must be paired, full_cache or fixed_budget");
        if (phase != "prepare" && phase != "run") throw std::runtime_error("execution_phase must be prepare or run");
        if (phase == "prepare" && branch == "paired") throw std::runtime_error("paired branch cannot be prepared independently");

        const int branch_capacity = branch == "full_cache" ? ctx_size : kv_capacity;
        const std::string branch_policy = branch == "full_cache" ? "oldest" : policy;
        const int branch_protect = branch == "full_cache" ? 0 : protect;
        rt.ensure(modelpath, ctx_size, branch_capacity, threads, gpu, 1, flash);
        llama_kv_cache_info allocated_info{};
        if (!llama_kv_cache_get_info(rt.ctx.get(), &allocated_info) ||
                allocated_info.capacity_cells != static_cast<uint64_t>(branch_capacity) || allocated_info.n_streams != 1)
            throw std::runtime_error("constructed KV cache does not match requested single-stream capacity");
        const json effective = {{"study_mode", study_mode}, {"logical_context_size", ctx_size},
                                {"kv_capacity_tokens", branch_capacity}, {"prefill_batch", prefill_batch},
                                {"threads", threads}, {"gpu_layers_requested", gpu}, {"protected_prefix", branch_protect},
                                {"seed", seed}, {"policy", branch_policy}, {"flash_attention", flash},
                                {"allocated_kv_cells", allocated_info.capacity_cells}, {"allocated_kv_bytes", allocated_info.allocated_bytes},
                                {"host_allocated_kv_bytes", allocated_info.host_allocated_bytes}, {"device_allocated_kv_bytes", allocated_info.device_allocated_bytes},
                                {"fixed_budget_branch", branch}, {"execution_phase", phase}};
        if (phase == "prepare") {
            llama_memory_clear(llama_get_memory(rt.ctx.get()), true);
            if (!llama_kv_cache_get_info(rt.ctx.get(), &allocated_info) || allocated_info.live_cells != 0)
                throw std::runtime_error("KV cache did not clear before the prepared branch");
            return {{"schema_version", 3}, {"config", c}, {"effective", effective}, {"prepared", true}};
        }

        auto vocab = llama_model_get_vocab(rt.model.get());
        const int vocab_size = llama_vocab_n_tokens(vocab);
        auto prompt = has_prompt_ids ? token_ids_from_json(c.at("prompt_token_ids"), vocab_size) : tokenize(vocab, prompt_text, true);
        auto target = has_target_ids ? token_ids_from_json(c.at("continuation_token_ids"), vocab_size) : tokenize(vocab, target_text, false);
        if (prompt.empty() || target.empty())
            throw std::runtime_error("fixed_budget_online prompt and continuation must each contain at least 1 token");
        if (prompt.size() + target.size() > static_cast<size_t>(ctx_size)) throw std::runtime_error("prompt + continuation exceeds configured logical context_size");

        if (branch == "full_cache") {
            auto baseline = run_fixed_budget(rt.ctx.get(), prompt, target, vocab_size, static_cast<size_t>(ctx_size), "oldest", 0, seed);
            return {{"schema_version", 3}, {"config", compact_token_config(c,prompt.size(),target.size())}, {"effective", effective},
                    {"prompt_token_count", prompt.size()}, {"continuation_token_count", target.size()},
                    {"selected_positions", json::array()}, {"eligible_positions", nullptr},
                    {"baseline", baseline}, {"ablated", nullptr}, {"branch_result", baseline}};
        }
        if (branch == "fixed_budget") {
            auto treatment = run_fixed_budget(rt.ctx.get(), prompt, target, vocab_size,
                                              static_cast<size_t>(kv_capacity), policy, protect, seed);
            return {{"schema_version", 3}, {"config", compact_token_config(c,prompt.size(),target.size())}, {"effective", effective},
                    {"prompt_token_count", prompt.size()}, {"continuation_token_count", target.size()},
                    {"selected_positions", json::array()}, {"eligible_positions", nullptr},
                    {"baseline", nullptr}, {"ablated", treatment}, {"branch_result", treatment}};
        }

        // Direct runner use can still request a paired full-cache/fixed-B result.
        // The study harness uses separate branch requests so peak GPU memory is
        // measured independently for the full-cache reference and the B treatment.
        rt.ensure(modelpath, ctx_size, ctx_size, threads, gpu, 1, flash);
        auto baseline = run_fixed_budget(rt.ctx.get(), prompt, target, vocab_size,
                                         static_cast<size_t>(ctx_size), "oldest", 0, seed);
        rt.ensure(modelpath, ctx_size, kv_capacity, threads, gpu, 1, flash);
        auto treatment = run_fixed_budget(rt.ctx.get(), prompt, target, vocab_size,
                                          static_cast<size_t>(kv_capacity), policy, protect, seed);
        return {{"schema_version", 3}, {"config", compact_token_config(c,prompt.size(),target.size())}, {"effective", effective},
                {"prompt_token_count", prompt.size()}, {"continuation_token_count", target.size()},
                {"selected_positions", json::array()}, {"eligible_positions", nullptr},
                {"baseline", baseline}, {"ablated", treatment},
                {"delta_mean_nll", treatment["mean_nll"].get<double>() - baseline["mean_nll"].get<double>()}};
    }

    if (study_mode != "postfill_ablation") throw std::runtime_error("study_mode must be postfill_ablation or fixed_budget_online");
    if (has_prompt_ids) throw std::runtime_error("token-id input is supported only for fixed_budget_online studies");
    if (kind != "delete" && kind != "zero") throw std::runtime_error("intervention must be delete or zero");
    if (part != "k" && part != "v" && part != "kv") throw std::runtime_error("component must be k, v or kv");
    if (layer < -1 || head < -1) throw std::runtime_error("layer/head must be -1 or nonnegative");
    if (kind == "delete" && (layer != -1 || head != -1 || part != "kv")) throw std::runtime_error("delete acts on both K and V across all layers and heads");
    Intervention spec{kind, layer, head, part == "k" ? 1 : part == "v" ? 2 : 3};
    const double fraction = c.value("fraction", 0.5);
    rt.ensure(modelpath, ctx_size, ctx_size, threads, gpu, prefill_batch, flash);
    auto vocab = llama_model_get_vocab(rt.model.get());
    auto prompt = tokenize(vocab, prompt_text, true);
    auto target = tokenize(vocab, target_text, false);
    if (prompt.size() < 3 || target.empty()) throw std::runtime_error("prompt needs at least 3 tokens and continuation at least 1");
    if (prompt.size() + target.size() > static_cast<size_t>(ctx_size)) throw std::runtime_error("prompt + continuation exceeds configured context_size");
    auto removed = choose_evictions(static_cast<int>(prompt.size() - 2), protect, fraction, policy, seed);
    auto baseline = run(rt.ctx.get(), prompt, target, {}, llama_vocab_n_tokens(vocab), spec, false, static_cast<size_t>(prefill_batch));
    auto treatment = run(rt.ctx.get(), prompt, target, removed, llama_vocab_n_tokens(vocab), spec, true, static_cast<size_t>(prefill_batch));
    return {{"schema_version", 2}, {"config", c},
            {"effective", {{"study_mode", study_mode}, {"context_size", ctx_size}, {"prefill_batch", prefill_batch}, {"threads", threads},
                            {"gpu_layers_requested", gpu}, {"protected_prefix", protect}, {"fraction", fraction}, {"seed", seed},
                            {"policy", policy}, {"intervention", kind}, {"component", part}, {"layer", layer}, {"head", head}, {"flash_attention", flash}}},
            {"prompt_token_ids", prompt}, {"continuation_token_ids", target},
            {"prompt_token_count", prompt.size()}, {"continuation_token_count", target.size()},
            {"selected_positions", removed},
            {"eligible_positions", prompt.size() - 2 - protect}, {"baseline", baseline}, {"ablated", treatment},
            {"delta_mean_nll", treatment["mean_nll"].get<double>() - baseline["mean_nll"].get<double>()}};
}
static json execute_preflight(const json &c, Runtime &rt) {
    std::string path=c.at("model"), flash=c.value("flash_attention",std::string("auto"));
    int context=c.at("context_size"), threads=c.at("threads"), gpu=c.at("gpu_layers");
    if(context<=0 || threads<=0 || gpu<0 || (flash!="auto" && flash!="enabled" && flash!="disabled")) throw std::runtime_error("invalid preflight runtime parameters");
    rt.ensure(path, context, context, threads, gpu, 1, flash);
    auto vocab=llama_model_get_vocab(rt.model.get());
    const int vocab_size=llama_vocab_n_tokens(vocab);
    json errors=json::array(); size_t max_prompt=0,max_total=0,count=0;
    auto add_error=[&](const std::string &id,const std::string &msg) { if(errors.size()<50) errors.push_back({{"id",id},{"error",msg}}); };
    size_t failures=0;
    // Postfill deletion chooses protected positions from the prompt already in
    // cache. Online fixed-budget eviction instead accumulates its protected
    // prefix as prompt and scored-target tokens stream in.
    bool has_postfill_condition=false;
    int max_postfill_protect=0;
    for(const auto &spec:c.at("conditions")) {
        if(spec.value("study_mode",std::string("postfill_ablation"))=="postfill_ablation") {
            has_postfill_condition=true;
            const int prefix=spec.value("protected_prefix",1);
            if(prefix<0) {
                ++failures;
                add_error(spec.value("name",std::string("unnamed-condition")),"protected_prefix must be nonnegative");
            } else {
                max_postfill_protect=std::max(max_postfill_protect,prefix);
            }
        }
    }
    for(const auto &item:c.at("items")) {
        const bool tokenized=item.contains("prompt_token_ids");
        if(tokenized==item.contains("prompt")) throw std::runtime_error("preflight item must contain either prompt text or prompt_token_ids");
        tokens p=tokenized?token_ids_from_json(item.at("prompt_token_ids"),vocab_size):tokenize(vocab,item.at("prompt").get<std::string>(),true);
        max_prompt=std::max(max_prompt,p.size());
        if(has_postfill_condition &&
                (p.size()<3 || static_cast<size_t>(max_postfill_protect)>p.size()-2)) {
            ++failures;
            add_error(item.at("id"),"prompt too short for protected prefix");
        } else if(p.empty()) {
            ++failures;
            add_error(item.at("id"),"prompt tokenizes to no tokens");
        }
        if(tokenized) {
            if(!item.contains("targets_token_ids") || !item.at("targets_token_ids").is_array()) throw std::runtime_error("tokenized preflight item needs targets_token_ids array");
            for(const auto &target:item.at("targets_token_ids")) {
                auto t=token_ids_from_json(target,vocab_size); ++count; max_total=std::max(max_total,p.size()+t.size());
                if(p.size()+t.size()>static_cast<size_t>(context)) { ++failures; add_error(item.at("id"),"context length exceeded"); }
            }
        } else {
            if(!item.contains("targets") || !item.at("targets").is_array()) throw std::runtime_error("preflight item needs targets array");
            for(const auto &target:item.at("targets")) {
                auto t=tokenize(vocab,target.get<std::string>(),false); ++count; max_total=std::max(max_total,p.size()+t.size());
                if(t.empty() || p.size()+t.size()>static_cast<size_t>(context)) { ++failures; add_error(item.at("id"),t.empty()?"empty tokenized continuation":"context length exceeded"); }
            }
        }
    }
    char arch[128]{}; int archlen=llama_model_meta_val_str(rt.model.get(),"general.architecture",arch,sizeof(arch));
    std::string architecture=archlen>=0?arch:"unknown"; int layers=llama_model_n_layer(rt.model.get()), heads=llama_model_n_head_kv(rt.model.get());
    for(const auto &spec:c.at("conditions")) {
        const std::string name = spec.value("name", std::string("unnamed-condition"));
        const std::string study_mode = spec.value("study_mode", std::string("postfill_ablation"));
        if (study_mode == "fixed_budget_online") {
            const int cap = spec.value("kv_capacity_tokens", 0);
            const int prefix = spec.value("protected_prefix", 0);
            const std::string policy = spec.value("policy", std::string("random"));
            const bool valid_capacity = cap > 0 && cap <= context && prefix >= 0 && prefix < cap;
            const bool valid_policy = (policy=="random" || policy=="oldest" || policy=="fifo" || policy=="newest" ||
                                       policy=="sliding_window" || policy=="streamingllm") &&
                                      !(policy=="sliding_window" && prefix!=0) && !(policy=="streamingllm" && prefix==0);
            if (!valid_capacity) { ++failures; add_error(name,"invalid kv_capacity_tokens/protected_prefix"); }
            if (!valid_policy) { ++failures; add_error(name,"unsupported fixed-budget policy: "+policy); }
            if (valid_capacity && valid_policy) {
                try {
                    rt.ensure(path, context, cap, threads, gpu, 1, flash);
                    llama_kv_cache_info info{};
                    if (!llama_kv_cache_get_info(rt.ctx.get(), &info) || info.capacity_cells != static_cast<uint64_t>(cap) || info.n_streams != 1) {
                        ++failures; add_error(name,"model did not construct an ordinary single-stream dense KV cache at requested capacity");
                    }
                } catch (const std::exception & e) {
                    ++failures; add_error(name,std::string("failed to construct fixed-capacity context: ")+e.what());
                }
            }
        } else if (study_mode != "postfill_ablation") {
            ++failures; add_error(name,"unknown study_mode: "+study_mode);
        }
        if(spec.value("intervention",std::string("delete"))=="zero") {
            if(architecture!="llama" && architecture!="qwen2" && architecture!="qwen3") { ++failures; add_error(name,"zero intervention unsupported architecture: "+architecture); }
            int layer=spec.value("layer",-1), head=spec.value("head",-1);
            if(layer>=layers || (heads>0 && head>=heads)) { ++failures; add_error(name,"layer/head index exceeds model dimensions"); }
        }
    }
    rt.ensure(path, context, context, threads, gpu, 1, flash);
    return {{"passed",failures==0},{"model_architecture",architecture},{"layers",layers},{"kv_heads_reported",heads},
            {"prompt_count",c.at("items").size()},{"continuation_count",count},{"max_prompt_tokens",max_prompt},
            {"max_total_tokens",max_total},{"failure_count",failures},{"first_errors",errors}};
}
static void process_files(const std::string &in, const std::string &out, Runtime &rt) {
    std::ifstream input(in); if(!input) throw std::runtime_error("cannot open config"); json c; input>>c;
    auto result=c.value("mode",std::string("run"))=="preflight"?execute_preflight(c,rt):execute(c,rt);
    std::ofstream output(out); if(!output) throw std::runtime_error("cannot open output");
    output<<result.dump(2)<<'\n'; if(!output) throw std::runtime_error("output write failed");
}
int main(int argc, char **argv) {
    try {
        Runtime runtime;
        if(argc==2 && std::string(argv[1])=="--worker") {
            std::string line;
            while(std::getline(std::cin,line)) {
                try { auto request=json::parse(line); process_files(request.at("input"),request.at("output"),runtime); std::cout<<json{{"ok",true}}.dump()<<std::endl; }
                catch(const std::exception &e) { runtime.discard(); std::cout<<json{{"ok",false},{"error",e.what()}}.dump()<<std::endl; }
            }
            return 0;
        }
        if(argc!=3) { std::cerr<<"usage: kv-ablation CONFIG.json OUTPUT.json\n"; return 2; }
        process_files(argv[1],argv[2],runtime); return 0;
    } catch(const std::exception &e) { std::cerr<<"kv-ablation: "<<e.what()<<'\n'; return 1; }
}
