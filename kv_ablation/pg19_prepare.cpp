#include "llama.h"
#include "json.hpp"
#include <openssl/evp.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;
using tokens = std::vector<llama_token>;

static std::string sha_stream(std::istream &in) {
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("SHA-256 init failed");
    }
    char buffer[65536];
    while (in) {
        in.read(buffer, sizeof(buffer));
        const auto count = in.gcount();
        if (count > 0 && EVP_DigestUpdate(ctx, buffer, static_cast<size_t>(count)) != 1) {
            EVP_MD_CTX_free(ctx);
            throw std::runtime_error("SHA-256 update failed");
        }
    }
    if (!in.eof()) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("SHA-256 read failed");
    }
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(ctx, digest, &length) != 1) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("SHA-256 final failed");
    }
    EVP_MD_CTX_free(ctx);
    std::ostringstream out;
    for (unsigned int i = 0; i < length; ++i) {
        static const char hex[] = "0123456789abcdef";
        out << hex[digest[i] >> 4] << hex[digest[i] & 0x0f];
    }
    return out.str();
}

static std::string sha_file(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot read file for SHA-256: " + path.string());
    return sha_stream(in);
}

static tokens tokenize_book(const llama_vocab *vocab, const std::string &text) {
    if (text.size() > static_cast<size_t>(INT32_MAX))
        throw std::runtime_error("A PG-19 book exceeds llama_tokenize's int32 byte-length limit");
    int32_t count = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, false, false);
    if (count == INT32_MIN) throw std::runtime_error("Tokenization size overflow");
    tokens result(static_cast<size_t>(count < 0 ? -count : count));
    count = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), result.data(),
                           static_cast<int32_t>(result.size()), false, false);
    if (count < 0) throw std::runtime_error("PG-19 book tokenization failed");
    result.resize(static_cast<size_t>(count));
    return result;
}

static int parse_positive(const char *text, const char *label) {
    size_t used = 0;
    const long long value = std::stoll(text, &used, 10);
    if (used != std::string(text).size() || value <= 0 || value > INT32_MAX)
        throw std::runtime_error(std::string(label) + " must be a positive int32");
    return static_cast<int>(value);
}

static void write_json_atomic(const fs::path &path, const json &value) {
    const fs::path temp = path.string() + ".tmp";
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot create " + temp.string());
        out << value.dump(2) << '\n';
        if (!out) throw std::runtime_error("Cannot write " + temp.string());
    }
    fs::rename(temp, path);
}

int main(int argc, char **argv) {
    try {
        if (argc != 7) {
            std::cerr << "usage: kv-pg19-prepare BOOKS.jsonl MODEL.gguf OUTPUT.jsonl CONTEXT_TOKENS PROMPT_TOKENS CONTINUATION_TOKENS\n";
            return 2;
        }
        const fs::path books_path = fs::absolute(argv[1]);
        const fs::path model_path = fs::absolute(argv[2]);
        const fs::path output_path = fs::absolute(argv[3]);
        const int context_tokens = parse_positive(argv[4], "CONTEXT_TOKENS");
        const int prompt_tokens = parse_positive(argv[5], "PROMPT_TOKENS");
        const int continuation_tokens = parse_positive(argv[6], "CONTINUATION_TOKENS");
        if (static_cast<int64_t>(prompt_tokens) + continuation_tokens != context_tokens)
            throw std::runtime_error("CONTEXT_TOKENS must equal PROMPT_TOKENS + CONTINUATION_TOKENS");
        if (!fs::is_regular_file(books_path) || !fs::is_regular_file(model_path))
            throw std::runtime_error("Books JSONL and model GGUF must both exist as regular files");
        if (prompt_tokens < 3) throw std::runtime_error("PROMPT_TOKENS must be at least 3");
        fs::create_directories(output_path.parent_path());
        const fs::path temp_path = output_path.string() + ".tmp";
        const std::string source_hash = sha_file(books_path);
        const std::string model_hash = sha_file(model_path);

        llama_backend_init();
        struct BackendGuard { ~BackendGuard() { llama_backend_free(); } } backend_guard;
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        model_params.vocab_only = true; // load GGUF tokenizer metadata only; do not allocate/repack weights
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(model_path.c_str(), model_params), llama_model_free);
        if (!model) throw std::runtime_error("Could not load model vocabulary from " + model_path.string());
        const llama_vocab *vocab = llama_model_get_vocab(model.get());
        const int vocabulary_size = llama_vocab_n_tokens(vocab);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        const bool add_eos = llama_vocab_get_add_eos(vocab);
        const int special_prompt_tokens = static_cast<int>(add_bos) + static_cast<int>(add_eos);
        if (prompt_tokens <= special_prompt_tokens)
            throw std::runtime_error("Prompt is too short after model-configured BOS/EOS tokens");
        const int body_prompt_tokens = prompt_tokens - special_prompt_tokens;
        const llama_token bos = llama_vocab_bos(vocab);
        const llama_token eos = llama_vocab_eos(vocab);
        if ((add_bos && (bos < 0 || bos >= vocabulary_size)) || (add_eos && (eos < 0 || eos >= vocabulary_size)))
            throw std::runtime_error("Model BOS/EOS token id is outside the vocabulary");

        std::ifstream in(books_path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open books JSONL");
        std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot create token-window JSONL: " + temp_path.string());
        json book_manifest = json::array();
        std::set<std::string> book_ids;
        std::string line;
        size_t books_seen = 0, books_with_windows = 0, windows_total = 0;
        size_t full_length_books = 0, full_length_windows = 0;
        size_t short_book_fallback_count = 0, short_book_fallback_windows = 0;
        size_t min_window_prompt_tokens = std::numeric_limits<size_t>::max(), max_window_prompt_tokens = 0;
        size_t min_window_target_tokens = std::numeric_limits<size_t>::max(), max_window_target_tokens = 0;
        size_t min_window_context_tokens = std::numeric_limits<size_t>::max(), max_window_context_tokens = 0;
        const size_t prompt_body_cap = static_cast<size_t>(body_prompt_tokens);
        const size_t continuation_cap = static_cast<size_t>(continuation_tokens);
        const size_t full_window_body_tokens = prompt_body_cap + continuation_cap;
        uint64_t source_tokens_total = 0, scored_tokens_total = 0;
        while (std::getline(in, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            const json book = json::parse(line);
            if (!book.contains("book_id") || !book["book_id"].is_string() ||
                book["book_id"].get<std::string>().empty() || !book.contains("text") || !book["text"].is_string())
                throw std::runtime_error("Each raw-book record needs a nonempty book_id and string text");
            const std::string book_id = book["book_id"].get<std::string>();
            if (!book_ids.insert(book_id).second) throw std::runtime_error("Duplicate PG-19 book_id: " + book_id);
            const std::string text = book["text"].get<std::string>();
            const tokens all = tokenize_book(vocab, text);
            const size_t n = all.size();
            ++books_seen;
            source_tokens_total += n;
            size_t book_windows = 0, window_index = 0;
            uint64_t book_scored_tokens = 0;
            size_t book_prompt_min = std::numeric_limits<size_t>::max(), book_prompt_max = 0;
            size_t book_target_min = std::numeric_limits<size_t>::max(), book_target_max = 0;
            size_t unscored_prefix_tokens = 0, unscored_suffix_tokens = 0;
            bool used_short_book_fallback = false;

            auto emit_window = [&](size_t start, size_t prompt_body_count, size_t target_count, bool fallback) {
                if (prompt_body_count == 0 || target_count == 0 || start > n ||
                    prompt_body_count > n - start || target_count > n - start - prompt_body_count)
                    throw std::runtime_error("Invalid prompt/target span for PG-19 book " + book_id);
                json prompt_ids = json::array();
                if (add_bos) prompt_ids.push_back(bos);
                for (size_t i = 0; i < prompt_body_count; ++i) prompt_ids.push_back(all[start + i]);
                if (add_eos) prompt_ids.push_back(eos);
                json target_ids = json::array();
                const size_t target_start = start + prompt_body_count;
                for (size_t i = 0; i < target_count; ++i) target_ids.push_back(all[target_start + i]);
                const size_t actual_prompt_tokens = prompt_ids.size();
                const size_t actual_context_tokens = actual_prompt_tokens + target_count;
                if (actual_prompt_tokens > static_cast<size_t>(prompt_tokens) ||
                    target_count > continuation_cap || actual_context_tokens > static_cast<size_t>(context_tokens))
                    throw std::runtime_error("Window exceeds configured prompt/target/context caps for " + book_id);
                const std::string id = book_id + "::window-" + std::to_string(window_index);
                json row = {{"id", id}, {"cluster_id", book_id}, {"book_id", book_id},
                            {"window_index", window_index}, {"window_start_token_index", start},
                            {"window_prompt_body_token_count", prompt_body_count},
                            {"source_token_count", n}, {"context_cap_tokens", context_tokens},
                            {"context_token_count", actual_context_tokens},
                            {"prompt_token_count", actual_prompt_tokens},
                            {"continuation_token_count", target_count},
                            {"short_book_fallback", fallback},
                            {"tokenizer_model_sha256", model_hash},
                            {"prompt_token_ids", std::move(prompt_ids)},
                            {"continuation_token_ids", std::move(target_ids)}};
                if (book.contains("short_book_title") && book["short_book_title"].is_string())
                    row["book_title"] = book["short_book_title"];
                if (book.contains("publication_date") && book["publication_date"].is_number_integer())
                    row["publication_date"] = book["publication_date"];
                if (book.contains("url") && book["url"].is_string()) row["source_url"] = book["url"];
                out << row.dump() << '\n';
                if (!out) throw std::runtime_error("Failed writing token window for " + id);
                ++book_windows;
                ++window_index;
                ++windows_total;
                book_scored_tokens += target_count;
                scored_tokens_total += static_cast<uint64_t>(target_count);
                book_prompt_min = std::min(book_prompt_min, actual_prompt_tokens);
                book_prompt_max = std::max(book_prompt_max, actual_prompt_tokens);
                book_target_min = std::min(book_target_min, target_count);
                book_target_max = std::max(book_target_max, target_count);
                min_window_prompt_tokens = std::min(min_window_prompt_tokens, actual_prompt_tokens);
                max_window_prompt_tokens = std::max(max_window_prompt_tokens, actual_prompt_tokens);
                min_window_target_tokens = std::min(min_window_target_tokens, target_count);
                max_window_target_tokens = std::max(max_window_target_tokens, target_count);
                min_window_context_tokens = std::min(min_window_context_tokens, actual_context_tokens);
                max_window_context_tokens = std::max(max_window_context_tokens, actual_context_tokens);
                if (fallback) ++short_book_fallback_windows;
                else ++full_length_windows;
            };

            if (n >= full_window_body_tokens) {
                ++full_length_books;
                for (size_t start = 0; start + full_window_body_tokens <= n; start += continuation_cap)
                    emit_window(start, prompt_body_cap, continuation_cap, false);
                unscored_prefix_tokens = prompt_body_cap;
                const size_t scored_end = prompt_body_cap + book_windows * continuation_cap;
                unscored_suffix_tokens = n > scored_end ? n - scored_end : 0;
            } else {
                if (n < 2) throw std::runtime_error("PG-19 short book has fewer than two tokenizer tokens: " + book_id);
                used_short_book_fallback = true;
                ++short_book_fallback_count;
                const size_t target_count = std::min(continuation_cap, n - 1);
                const size_t prompt_body_count = n - target_count;
                emit_window(0, prompt_body_count, target_count, true);
                unscored_prefix_tokens = prompt_body_count;
                unscored_suffix_tokens = 0;
            }
            if (book_windows) ++books_with_windows;
            book_manifest.push_back({{"book_id", book_id}, {"title", book.value("short_book_title", std::string())},
                                     {"source_token_count", n}, {"window_count", book_windows},
                                     {"short_book_fallback_used", used_short_book_fallback},
                                     {"scored_target_tokens", book_scored_tokens},
                                     {"window_prompt_token_count_min", book_prompt_min},
                                     {"window_prompt_token_count_max", book_prompt_max},
                                     {"window_continuation_token_count_min", book_target_min},
                                     {"window_continuation_token_count_max", book_target_max},
                                     {"unscored_prefix_tokens", unscored_prefix_tokens},
                                     {"unscored_suffix_tokens", unscored_suffix_tokens}});
            if (books_seen % 10 == 0) std::cerr << "Tokenized " << books_seen << " books; windows=" << windows_total
                                                  << "; book clusters=" << books_with_windows << '\n';
        }
        out.close();
        if (!out) throw std::runtime_error("Could not finalize token-window JSONL");
        if (books_seen == 0 || windows_total == 0) throw std::runtime_error("No PG-19 books produced a complete context/target window");
        fs::rename(temp_path, output_path);

        json manifest = {{"schema_version", 2}, {"source_books_path", books_path.string()},
                         {"source_books_sha256", source_hash}, {"tokenizer_model_path", model_path.string()},
                         {"tokenizer_model_sha256", model_hash}, {"context_tokens", context_tokens},
                         {"prompt_tokens", prompt_tokens}, {"continuation_tokens", continuation_tokens},
                         {"max_context_tokens", context_tokens}, {"max_prompt_tokens", prompt_tokens},
                         {"max_continuation_tokens", continuation_tokens},
                         {"length_policy", "full windows use max prompt/target; books shorter than a full window use one fallback with target=min(max_continuation_tokens,n-1) and prompt=n-target"},
                         {"window_lengths_variable", short_book_fallback_count > 0},
                         {"window_stride_tokens", continuation_tokens}, {"prompt_body_tokens_max", body_prompt_tokens},
                         {"prompt_add_bos", add_bos}, {"prompt_add_eos", add_eos},
                         {"book_count", books_seen}, {"full_length_books", full_length_books},
                         {"short_book_fallback_count", short_book_fallback_count},
                         {"full_length_window_count", full_length_windows},
                         {"short_book_fallback_window_count", short_book_fallback_windows},
                         {"books_with_windows", books_with_windows},
                         {"books_without_windows", books_seen - books_with_windows},
                         {"independent_book_clusters", books_with_windows}, {"window_count", windows_total},
                         {"window_prompt_token_count_min", min_window_prompt_tokens},
                         {"window_prompt_token_count_max", max_window_prompt_tokens},
                         {"window_continuation_token_count_min", min_window_target_tokens},
                         {"window_continuation_token_count_max", max_window_target_tokens},
                         {"window_context_token_count_min", min_window_context_tokens},
                         {"window_context_token_count_max", max_window_context_tokens},
                         {"source_tokens_total", source_tokens_total}, {"scored_target_tokens_total", scored_tokens_total},
                         {"prepared_jsonl_path", output_path.string()}, {"prepared_jsonl_sha256", sha_file(output_path)},
                         {"books", std::move(book_manifest)}};
        write_json_atomic(output_path.string() + ".manifest.json", manifest);
        std::cout << "Prepared " << windows_total << " windows from " << books_seen << " books; "
                  << books_with_windows << " independent book clusters. Short-book fallback books="
                  << short_book_fallback_count << ".\n"
                  << "Caps: context=" << context_tokens << ", prompt=" << prompt_tokens
                  << ", continuation=" << continuation_tokens << ".\n"
                  << "JSONL: " << output_path << "\nManifest: " << output_path.string() << ".manifest.json\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "kv-pg19-prepare: " << e.what() << '\n';
        return 1;
    }
}
