#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
struct SpeedAIModel {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    std::atomic<bool> stop{false};
    std::mutex generation_mutex;
};

thread_local std::string last_error;

#if defined(__GNUC__)
#define SPEEDAI_API __attribute__((visibility("default")))
#else
#define SPEEDAI_API
#endif

void set_error(const char * message) {
    last_error = message ? message : "Unknown llama.cpp error";
}
}

extern "C" {

using speedai_token_callback = int (*)(const char * text, void * user_data);

SPEEDAI_API const char * speedai_llama_last_error() {
    return last_error.c_str();
}

SPEEDAI_API void * speedai_llama_create(const char * model_path, int32_t context_size) {
    last_error.clear();
    if (!model_path || !*model_path) {
        set_error("Select a GGUF model file first.");
        return nullptr;
    }

    llama_backend_init();
    auto * state = new SpeedAIModel();

    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0; // portable CPU baseline across Android devices
    state->model = llama_model_load_from_file(model_path, model_params);
    if (!state->model) {
        set_error("llama.cpp could not load this GGUF model.");
        delete state;
        return nullptr;
    }

    auto context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(std::max<int32_t>(512, context_size));
    context_params.n_batch = std::min<uint32_t>(context_params.n_ctx, 512);
    context_params.n_ubatch = context_params.n_batch;
    const auto hardware_threads = std::thread::hardware_concurrency();
    context_params.n_threads = static_cast<int32_t>(std::max(2u, hardware_threads > 2 ? hardware_threads - 1 : 2u));
    context_params.n_threads_batch = context_params.n_threads;
    state->context = llama_init_from_model(state->model, context_params);
    if (!state->context) {
        set_error("llama.cpp could not create an inference context.");
        llama_model_free(state->model);
        delete state;
        return nullptr;
    }
    return state;
}

SPEEDAI_API int32_t speedai_llama_generate(
    void * handle,
    const char ** roles,
    const char ** contents,
    int32_t message_count,
    int32_t max_tokens,
    float temperature,
    speedai_token_callback callback,
    void * user_data
) {
    auto * state = static_cast<SpeedAIModel *>(handle);
    if (!state || !roles || !contents || message_count <= 0 || !callback) {
        set_error("Invalid generation arguments.");
        return -1;
    }
    std::lock_guard<std::mutex> lock(state->generation_mutex);
    state->stop.store(false);
    last_error.clear();

    // Every request includes the full history, so begin with an empty KV cache.
    llama_memory_clear(llama_get_memory(state->context), true);

    std::vector<llama_chat_message> messages;
    messages.reserve(static_cast<size_t>(message_count));
    for (int32_t i = 0; i < message_count; ++i) {
        messages.push_back({roles[i], contents[i]});
    }

    const char * chat_template = llama_model_chat_template(state->model, nullptr);
    int32_t template_size = llama_chat_apply_template(chat_template, messages.data(), messages.size(), true, nullptr, 0);
    if (template_size <= 0) {
        set_error("This model has no supported chat template.");
        return -2;
    }
    std::vector<char> prompt(static_cast<size_t>(template_size) + 1);
    template_size = llama_chat_apply_template(chat_template, messages.data(), messages.size(), true, prompt.data(), static_cast<int32_t>(prompt.size()));
    if (template_size <= 0) {
        set_error("Could not format the chat prompt for this model.");
        return -2;
    }

    const auto * vocab = llama_model_get_vocab(state->model);
    std::vector<llama_token> tokens(std::max<int32_t>(template_size + 32, 256));
    int32_t token_count = llama_tokenize(vocab, prompt.data(), template_size, tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (token_count < 0) {
        tokens.resize(static_cast<size_t>(-token_count));
        token_count = llama_tokenize(vocab, prompt.data(), template_size, tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    }
    if (token_count <= 0) {
        set_error("Could not tokenize the chat prompt.");
        return -3;
    }
    tokens.resize(static_cast<size_t>(token_count));

    const int32_t batch_size = static_cast<int32_t>(llama_n_batch(state->context));
    if (batch_size <= 0) {
        set_error("The inference context has an invalid batch size.");
        return -4;
    }
    for (int32_t offset = 0; offset < token_count; offset += batch_size) {
        const int32_t count = std::min(batch_size, token_count - offset);
        auto batch = llama_batch_get_one(tokens.data() + offset, count);
        if (llama_decode(state->context, batch) != 0) {
            set_error("Prompt evaluation failed; the model may exceed available memory.");
            return -4;
        }
    }

    auto sampler_params = llama_sampler_chain_default_params();
    auto * sampler = llama_sampler_chain_init(sampler_params);
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.95f, 1));
    if (temperature > 0.001f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    } else {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    }

    int32_t generated = 0;
    const int32_t limit = std::max<int32_t>(1, max_tokens);
    while (generated < limit && !state->stop.load()) {
        const llama_token token = llama_sampler_sample(sampler, state->context, -1);
        if (llama_vocab_is_eog(vocab, token)) break;

        char piece[512];
        int32_t piece_size = llama_token_to_piece(vocab, token, piece, sizeof(piece) - 1, 0, false);
        if (piece_size < 0) {
            std::vector<char> larger(static_cast<size_t>(-piece_size) + 1);
            piece_size = llama_token_to_piece(vocab, token, larger.data(), static_cast<int32_t>(larger.size()) - 1, 0, false);
            if (piece_size > 0) {
                larger[static_cast<size_t>(piece_size)] = '\0';
                if (callback(larger.data(), user_data) != 0) break;
            }
        } else if (piece_size > 0) {
            piece[piece_size] = '\0';
            if (callback(piece, user_data) != 0) break;
        }

        auto next_batch = llama_batch_get_one(const_cast<llama_token *>(&token), 1);
        if (llama_decode(state->context, next_batch) != 0) {
            set_error("Token decoding failed.");
            llama_sampler_free(sampler);
            return -5;
        }
        ++generated;
    }
    llama_sampler_free(sampler);
    return state->stop.load() ? 1 : 0;
}

SPEEDAI_API void speedai_llama_stop(void * handle) {
    auto * state = static_cast<SpeedAIModel *>(handle);
    if (state) state->stop.store(true);
}

SPEEDAI_API void speedai_llama_destroy(void * handle) {
    auto * state = static_cast<SpeedAIModel *>(handle);
    if (!state) return;
    speedai_llama_stop(state);
    if (state->context) llama_free(state->context);
    if (state->model) llama_model_free(state->model);
    delete state;
}

}
