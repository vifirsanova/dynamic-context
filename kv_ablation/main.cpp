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
struct Runtime {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::string loaded_path, loaded_flash;
    int loaded_ctx=0, loaded_threads=0, loaded_gpu=-1;
    Runtime() { llama_backend_init(); }
    ~Runtime() { ctx.reset(); model.reset(); llama_backend_free(); }
    // A request may fail after changing part of the KV cache. Drop both context
    // and model before accepting another request on this persistent worker.
    void discard() noexcept {
        ctx.reset(); model.reset(); loaded_path.clear(); loaded_flash.clear();
        loaded_ctx=0; loaded_threads=0; loaded_gpu=-1;
    }
    void ensure(const std::string &path, int size, int threads, int gpu, const std::string &flash) {
        if (model && ctx && path==loaded_path && size==loaded_ctx && threads==loaded_threads && gpu==loaded_gpu && flash==loaded_flash) return;
        ctx.reset(); model.reset();
        if (gpu > 0 && !llama_supports_gpu_offload()) throw std::runtime_error("GPU offload requested but no offload backend is available");
        auto mp=llama_model_default_params(); mp.n_gpu_layers=gpu;
        model.reset(llama_model_load_from_file(path.c_str(),mp));
        if (!model) throw std::runtime_error("model load failed");
        auto cp=llama_context_default_params(); cp.n_ctx=size; cp.n_threads=threads; cp.n_threads_batch=threads; cp.n_batch=128; cp.n_ubatch=128;
        if(flash=="enabled") cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if(flash=="disabled") cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx.reset(llama_init_from_model(model.get(),cp)); if(!ctx) { model.reset(); throw std::runtime_error("context creation failed"); }
        loaded_path=path; loaded_ctx=size; loaded_threads=threads; loaded_gpu=gpu; loaded_flash=flash;
    }
};
static json execute(const json &c, Runtime &rt) {
    std::string modelpath = c.at("model"), prompt_text = c.at("prompt"), target_text = c.at("continuation");
    int ctx_size = c.value("context_size", 2048), threads = c.value("threads", 4), gpu = c.value("gpu_layers", 0);
    int prefill_batch = c.value("prefill_batch", 1);
    int protect = c.value("protected_prefix", 1); double fraction = c.value("fraction", 0.5);
    uint32_t seed = c.value("seed", uint32_t(42)); std::string policy = c.value("policy", "random");
    std::string kind = c.value("intervention", "delete"), part = c.value("component", "kv");
    int layer = c.value("layer", -1), head = c.value("head", -1);
    std::string flash = c.value("flash_attention", "auto");
    if (kind != "delete" && kind != "zero") throw std::runtime_error("intervention must be delete or zero");
    if (part != "k" && part != "v" && part != "kv") throw std::runtime_error("component must be k, v or kv");
    if (layer < -1 || head < -1) throw std::runtime_error("layer/head must be -1 or nonnegative");
    if (kind == "delete" && (layer != -1 || head != -1 || part != "kv")) throw std::runtime_error("delete acts on both K and V across all layers and heads");
    if (flash != "auto" && flash != "enabled" && flash != "disabled") throw std::runtime_error("invalid flash_attention");
    Intervention spec{kind, layer, head, part == "k" ? 1 : part == "v" ? 2 : 3};
    if (ctx_size <= 0 || threads <= 0 || gpu < 0 || prefill_batch<1 || prefill_batch>128) throw std::runtime_error("invalid context_size, threads, gpu_layers or prefill_batch");
    rt.ensure(modelpath,ctx_size,threads,gpu,flash);
    auto vocab=llama_model_get_vocab(rt.model.get()); auto prompt=tokenize(vocab,prompt_text,true); auto target=tokenize(vocab,target_text,false);
    if(prompt.size()<3 || target.empty()) throw std::runtime_error("prompt needs at least 3 tokens and continuation at least 1");
    if(prompt.size()+target.size()>static_cast<size_t>(ctx_size)) throw std::runtime_error("prompt + continuation exceeds configured context_size");
    auto removed=choose_evictions(static_cast<int>(prompt.size()-2),protect,fraction,policy,seed);
    auto baseline=run(rt.ctx.get(),prompt,target,{},llama_vocab_n_tokens(vocab),spec,false,static_cast<size_t>(prefill_batch));
    auto treatment=run(rt.ctx.get(),prompt,target,removed,llama_vocab_n_tokens(vocab),spec,true,static_cast<size_t>(prefill_batch));
    return {{"schema_version",2},{"config",c},{"effective",{{"context_size",ctx_size},{"prefill_batch",prefill_batch},{"threads",threads},{"gpu_layers_requested",gpu},{"protected_prefix",protect},{"fraction",fraction},{"seed",seed},{"policy",policy},{"intervention",kind},{"component",part},{"layer",layer},{"head",head},{"flash_attention",flash}}},
            {"prompt_token_ids",prompt},{"continuation_token_ids",target},{"selected_positions",removed},
            {"eligible_positions",prompt.size()-2-protect},{"baseline",baseline},{"ablated",treatment},
            {"delta_mean_nll",treatment["mean_nll"].get<double>()-baseline["mean_nll"].get<double>()}};
}
static json execute_preflight(const json &c, Runtime &rt) {
    std::string path=c.at("model"), flash=c.value("flash_attention",std::string("auto"));
    int context=c.at("context_size"), threads=c.at("threads"), gpu=c.at("gpu_layers"), protect=c.value("max_protected_prefix",1);
    if(context<=0 || threads<=0 || gpu<0 || protect<0 || (flash!="auto" && flash!="enabled" && flash!="disabled")) throw std::runtime_error("invalid preflight runtime parameters");
    rt.ensure(path,context,threads,gpu,flash);
    auto vocab=llama_model_get_vocab(rt.model.get()); json errors=json::array(); size_t max_prompt=0,max_total=0,count=0;
    auto add_error=[&](const std::string &id,const std::string &msg) { if(errors.size()<50) errors.push_back({{"id",id},{"error",msg}}); };
    size_t failures=0;
    for(const auto &item:c.at("items")) {
        auto p=tokenize(vocab,item.at("prompt"),true); max_prompt=std::max(max_prompt,p.size());
        if(p.size()<3 || static_cast<size_t>(protect)>p.size()-2) { ++failures; add_error(item.at("id"),"prompt too short for protected prefix"); }
        for(const auto &target:item.at("targets")) {
            auto t=tokenize(vocab,target.get<std::string>(),false); ++count; max_total=std::max(max_total,p.size()+t.size());
            if(t.empty() || p.size()+t.size()>static_cast<size_t>(context)) { ++failures; add_error(item.at("id"),t.empty()?"empty tokenized continuation":"context length exceeded"); }
        }
    }
    char arch[128]{}; int archlen=llama_model_meta_val_str(rt.model.get(),"general.architecture",arch,sizeof(arch));
    std::string architecture=archlen>=0?arch:"unknown"; int layers=llama_model_n_layer(rt.model.get()), heads=llama_model_n_head_kv(rt.model.get());
    for(const auto &spec:c.at("conditions")) {
        if(spec.value("intervention",std::string("delete"))=="zero") {
            if(architecture!="llama" && architecture!="qwen2" && architecture!="qwen3") { ++failures; add_error(spec.at("name"),"zero intervention unsupported architecture: "+architecture); }
            int layer=spec.value("layer",-1), head=spec.value("head",-1);
            if(layer>=layers || (heads>0 && head>=heads)) { ++failures; add_error(spec.at("name"),"layer/head index exceeds model dimensions"); }
        }
    }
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
