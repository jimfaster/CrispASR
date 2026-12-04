#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <fcntl.h>
#include <io.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "crispasr.h"
#include "crispasr_session.h"
#include "ggml-backend.h"

struct parakeet_live;
extern "C" {
parakeet_live* crispasr_parakeet_live_begin(parakeet_context* ctx, int left_ms, int chunk_ms, int right_ms);
int crispasr_parakeet_live_feed(parakeet_live* live, const float* pcm, int n_samples);
parakeet_result* crispasr_parakeet_live_partial(parakeet_live* live);
parakeet_result* crispasr_parakeet_live_finish(parakeet_live* live);
void crispasr_parakeet_live_free(parakeet_live* live);
int crispasr_parakeet_set_language(parakeet_context* ctx, const char* language);
}

enum : uint8_t {
    PK_RECOGNIZE = 1,
    PK_SET_LANGUAGE,
    PK_LIVE_BEGIN,
    PK_LIVE_FEED,
    PK_LIVE_PARTIAL,
    PK_LIVE_FINISH,
    PK_LIVE_FREE,
    WH_TRANSCRIBE,
    WH_DETECT,
    CO_TRANSCRIBE,
    CANCEL,
    CONTINUE,
};

enum : uint8_t { RESULT = 0, PROGRESS, FAILURE, LOG, QUERY };

static whisper_context* g_whisper = nullptr;
static parakeet_context* g_parakeet = nullptr;
static cohere_context* g_cohere = nullptr;
static parakeet_live* g_live = nullptr;
static int g_threads = 4;
static int g_proto = -1;
static std::mutex g_send_lock;
static std::atomic<uint32_t> g_cancelled{0};
static std::atomic<uint32_t> g_query{0};
static std::atomic<bool> g_stopping{false};

template <typename T> static void put(std::string& out, T value) {
    out.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

static void put_str(std::string& out, const char* text) {
    const uint32_t length = text ? (uint32_t)strlen(text) : 0;
    put(out, length);
    out.append(text ? text : "", length);
}

static std::string text_body(const char* text) {
    std::string body;
    put_str(body, text);
    return body;
}

static void send(uint32_t id, uint8_t kind, const std::string& body) {
    std::string frame;
    frame.reserve(9 + body.size());
    put(frame, (uint32_t)(5 + body.size()));
    put(frame, id);
    put(frame, kind);
    frame += body;
    std::lock_guard<std::mutex> guard(g_send_lock);
    const char* at = frame.data();
    size_t left = frame.size();
    while (left > 0) {
        const int written = _write(g_proto, at, (unsigned)std::min<size_t>(left, 1u << 30));
        if (written <= 0)
            _exit(1);
        at += written;
        left -= (size_t)written;
    }
}

static bool read_exact(char* out, size_t length) {
    while (length > 0) {
        const int got = _read(0, out, (unsigned)std::min<size_t>(length, 1u << 30));
        if (got <= 0)
            return false;
        out += got;
        length -= (size_t)got;
    }
    return true;
}

struct Request {
    uint32_t id = 0;
    uint8_t op = 0;
    std::vector<float> storage;
    size_t size = 0;
    size_t at = 5;

    const char* data() const { return reinterpret_cast<const char*>(storage.data()); }

    void need(size_t length) const {
        if (size - at < length)
            throw std::runtime_error("malformed request");
    }

    template <typename T> T get() {
        need(sizeof(T));
        T value;
        memcpy(&value, data() + at, sizeof(T));
        at += sizeof(T);
        return value;
    }

    std::string str() {
        const uint32_t length = get<uint32_t>();
        need(length);
        std::string value(data() + at, length);
        at += length;
        return value;
    }

    std::vector<float> pcm() {
        const size_t count = get<uint32_t>();
        need(count * sizeof(float));
        memmove(storage.data(), data() + at, count * sizeof(float));
        at = size;
        std::vector<float> samples = std::move(storage);
        samples.resize(count);
        return samples;
    }
};

struct Call {
    uint32_t id;
    bool ask;
};

static Call begin_call(Request& request) {
    const bool ask = request.get<uint8_t>() != 0;
    g_query = 0;
    return Call{request.id, ask};
}

static bool abort_requested(void* data) {
    const Call* call = static_cast<const Call*>(data);
    if (g_stopping || g_cancelled == call->id)
        return true;
    uint32_t idle = 0;
    if (call->ask && g_query.compare_exchange_strong(idle, call->id))
        send(call->id, QUERY, std::string());
    return false;
}

static void on_whisper_progress(whisper_context*, struct whisper_state*, int progress, void* data) {
    std::string body;
    put(body, (float)progress);
    send(static_cast<const Call*>(data)->id, PROGRESS, body);
}

static void on_cohere_progress(int processed, int total, void* data) {
    std::string body;
    put(body, processed * 100.0f / total);
    send(static_cast<const Call*>(data)->id, PROGRESS, body);
}

static void on_log(enum ggml_log_level level, const char* text, void*) {
    if (level != GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_ERROR)
        return;
    std::string body;
    put(body, (uint8_t)level);
    put_str(body, text);
    send(0, LOG, body);
}

template <typename R>
static std::string result_body(R* result, const char* (*text)(R*), int (*count)(R*), const char* (*token_text)(R*, int),
                               int64_t (*t0)(R*, int), int64_t (*t1)(R*, int), float (*p)(R*, int)) {
    std::string body;
    put_str(body, text(result));
    const int tokens = count(result);
    put(body, (uint32_t)tokens);
    for (int i = 0; i < tokens; i++) {
        put_str(body, token_text(result, i));
        put(body, t0(result, i));
        put(body, t1(result, i));
        put(body, p(result, i));
    }
    return body;
}

static std::string parakeet_body(parakeet_result* result, const char* failure) {
    if (!result)
        throw std::runtime_error(failure);
    std::string body = result_body(result, crispasr_parakeet_result_text, crispasr_parakeet_result_n_tokens,
                                   crispasr_parakeet_result_token_text, crispasr_parakeet_result_token_t0,
                                   crispasr_parakeet_result_token_t1, crispasr_parakeet_result_token_p);
    crispasr_parakeet_result_free(result);
    return body;
}

static std::string whisper_transcribe(Request& request) {
    Call call = begin_call(request);
    const std::string language = request.str();
    const bool translate = request.get<uint8_t>() != 0;
    const bool timing = request.get<uint8_t>() != 0;
    const std::string prompt = request.str();
    const bool use_vad = request.get<uint8_t>() != 0;
    const std::string vad_path = request.str();
    const int32_t min_silence_ms = request.get<int32_t>();
    std::vector<float> pcm = request.pcm();

    whisper_full_params* params = whisper_full_default_params_by_ref(CRISPASR_SAMPLING_GREEDY);
    if (!params)
        throw std::runtime_error("CrispASR could not allocate Whisper settings");
    crispasr_params_set_abort_callback(params, abort_requested, &call);
    crispasr_params_set_progress_callback(params, on_whisper_progress, &call);
    crispasr_params_set_language(params, language.c_str());
    crispasr_params_set_translate(params, translate);
    crispasr_params_set_detect_language(params, 0);
    crispasr_params_set_token_timestamps(params, timing);
    crispasr_params_set_n_threads(params, g_threads);
    crispasr_params_set_no_context(params, 1);
    crispasr_params_set_print_realtime(params, 0);
    crispasr_params_set_print_progress(params, 0);
    crispasr_params_set_print_timestamps(params, 0);
    crispasr_params_set_print_special(params, 0);
    if (!prompt.empty())
        crispasr_params_set_initial_prompt(params, prompt.c_str());
    crispasr_params_set_vad(params, use_vad);
    crispasr_params_set_vad_model_path(params, vad_path.c_str());
    crispasr_params_set_vad_threshold(params, 0.5f);
    crispasr_params_set_vad_min_speech_ms(params, 0);
    crispasr_params_set_vad_min_silence_ms(params, min_silence_ms);
    crispasr_params_set_vad_speech_pad_ms(params, 400);
    const int status = whisper_full_by_ref(g_whisper, params, pcm.data(), (int)pcm.size());
    whisper_free_params(params);
    if (status != 0)
        throw std::runtime_error("CrispASR Whisper transcription failed (" + std::to_string(status) + ")");

    std::string body;
    const int segments = whisper_full_n_segments(g_whisper);
    if (!timing) {
        put(body, (uint32_t)segments);
        for (int s = 0; s < segments; s++)
            put_str(body, whisper_full_get_segment_text(g_whisper, s));
        return body;
    }
    uint32_t count = 0;
    put(body, count);
    for (int s = 0; s < segments; s++) {
        const int tokens = whisper_full_n_tokens(g_whisper, s);
        for (int t = 0; t < tokens; t++) {
            put_str(body, whisper_full_get_token_text(g_whisper, s, t));
            put(body, crispasr_token_original_t0(g_whisper, s, t));
            put(body, crispasr_token_original_t1(g_whisper, s, t));
            put(body, crispasr_token_p(g_whisper, s, t));
            count++;
        }
    }
    memcpy(&body[0], &count, sizeof(count));
    return body;
}

static std::string run_op(Request& request) {
    const uint8_t op = request.op;
    if ((op <= PK_LIVE_FREE && !g_parakeet) || ((op == WH_TRANSCRIBE || op == WH_DETECT) && !g_whisper) ||
        (op == CO_TRANSCRIBE && !g_cohere))
        throw std::runtime_error("unknown request");
    std::string body;
    switch (op) {
    case PK_RECOGNIZE: {
        Call call = begin_call(request);
        const int64_t offset_cs = request.get<int64_t>();
        std::vector<float> pcm = request.pcm();
        return parakeet_body(crispasr_parakeet_transcribe_with_abort(g_parakeet, pcm.data(), (int)pcm.size(),
                                                                     offset_cs, abort_requested, &call),
                             "CrispASR Parakeet transcription failed");
    }
    case PK_SET_LANGUAGE: {
        const std::string language = request.str();
        put(body, (int32_t)crispasr_parakeet_set_language(g_parakeet, language.c_str()));
        return body;
    }
    case PK_LIVE_BEGIN: {
        const int32_t chunk_ms = request.get<int32_t>();
        if (g_live)
            crispasr_parakeet_live_free(g_live);
        g_live = crispasr_parakeet_live_begin(g_parakeet, 0, chunk_ms, 0);
        put(body, (uint8_t)(g_live != nullptr));
        return body;
    }
    case PK_LIVE_FEED: {
        std::vector<float> pcm = request.pcm();
        float none = 0.0f;
        if (crispasr_parakeet_live_feed(g_live, pcm.empty() ? &none : pcm.data(), (int)pcm.size()))
            throw std::runtime_error("CrispASR Parakeet live transcription failed");
        return body;
    }
    case PK_LIVE_PARTIAL: {
        parakeet_result* result = crispasr_parakeet_live_partial(g_live);
        put_str(body, result ? crispasr_parakeet_result_text(result) : nullptr);
        if (result)
            crispasr_parakeet_result_free(result);
        return body;
    }
    case PK_LIVE_FINISH:
        return parakeet_body(crispasr_parakeet_live_finish(g_live), "CrispASR Parakeet live transcription failed");
    case PK_LIVE_FREE:
        if (g_live)
            crispasr_parakeet_live_free(g_live);
        g_live = nullptr;
        return body;
    case WH_TRANSCRIBE:
        return whisper_transcribe(request);
    case WH_DETECT: {
        Call call = begin_call(request);
        std::vector<float> pcm = request.pcm();
        char code[16] = {0};
        const float probability = crispasr_detect_language_with_abort(
            g_whisper, pcm.data(), (int)pcm.size(), g_threads, code, (int)sizeof(code), abort_requested, &call);
        if (probability < 0) {
            char message[64];
            snprintf(message, sizeof(message), "CrispASR language detection failed (%g)", probability);
            throw std::runtime_error(message);
        }
        put_str(body, code);
        put(body, probability);
        return body;
    }
    case CO_TRANSCRIBE: {
        Call call = begin_call(request);
        const std::string language = request.str();
        std::vector<float> pcm = request.pcm();
        cohere_result* result =
            crispasr_cohere_transcribe_with_progress(g_cohere, pcm.data(), (int)pcm.size(), language.c_str(),
                                                     abort_requested, &call, on_cohere_progress, &call);
        if (!result)
            throw std::runtime_error("CrispASR Cohere transcription failed");
        body = result_body(result, crispasr_cohere_result_text, crispasr_cohere_result_n_tokens,
                           crispasr_cohere_result_token_text, crispasr_cohere_result_token_t0,
                           crispasr_cohere_result_token_t1, crispasr_cohere_result_token_p);
        crispasr_cohere_result_free(result);
        return body;
    }
    default:
        throw std::runtime_error("unknown request");
    }
}

static void answer(Request& request) {
    try {
        send(request.id, RESULT, run_op(request));
    } catch (const std::exception& error) {
        send(request.id, FAILURE, text_body(error.what()));
    }
}

struct Lane {
    std::mutex lock;
    std::condition_variable ready;
    std::deque<Request> queue;
    bool closed = false;
    std::thread thread;

    void start() {
        thread = std::thread([this] { run(); });
    }

    void push(Request&& request) {
        {
            std::lock_guard<std::mutex> guard(lock);
            queue.push_back(std::move(request));
        }
        ready.notify_one();
    }

    void close() {
        {
            std::lock_guard<std::mutex> guard(lock);
            closed = true;
            queue.clear();
        }
        ready.notify_one();
        thread.join();
    }

    void run() {
        for (;;) {
            Request request;
            {
                std::unique_lock<std::mutex> guard(lock);
                ready.wait(guard, [this] { return closed || !queue.empty(); });
                if (closed)
                    return;
                request = std::move(queue.front());
                queue.pop_front();
            }
            answer(request);
        }
    }
};

static std::string utf8(const wchar_t* text) {
    const int length = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    std::string out(length > 1 ? length - 1 : 0, '\0');
    if (length > 1)
        WideCharToMultiByte(CP_UTF8, 0, text, -1, &out[0], length, nullptr, nullptr);
    return out;
}

static std::string load_model(const std::string& engine, const std::string& model_path, bool gpu) {
    if (engine == "parakeet") {
        g_parakeet = crispasr_parakeet_init_with_gpu(model_path.c_str(), g_threads, 0, gpu);
        if (!g_parakeet)
            throw std::runtime_error("CrispASR could not load the Parakeet GGUF model");
        return text_body(crispasr_parakeet_backend_name(g_parakeet));
    }
    if (engine == "cohere") {
        g_cohere = crispasr_cohere_init_with_gpu(model_path.c_str(), g_threads, 0, gpu);
        if (!g_cohere)
            throw std::runtime_error("CrispASR could not load the Cohere GGUF model");
        return text_body(crispasr_cohere_backend_name(g_cohere));
    }
    if (engine != "whisper")
        throw std::runtime_error("CrispASR speech worker does not know the engine " + engine);
    whisper_context_params* params = whisper_context_default_params_by_ref();
    if (!params)
        throw std::runtime_error("CrispASR could not allocate Whisper load settings");
    crispasr_ctx_params_set_gpu(params, gpu, 0);
    g_whisper = whisper_init_from_file_with_params_by_ref(model_path.c_str(), params);
    whisper_free_context_params(params);
    if (!g_whisper)
        throw std::runtime_error("CrispASR could not load the Whisper model");
    return text_body(crispasr_whisper_backend_name(g_whisper));
}

int wmain(int argc, wchar_t** argv) {
    g_proto = _dup(_fileno(stdout));
    if (g_proto < 0 || _dup2(_fileno(stderr), _fileno(stdout)) != 0)
        return 3;
    _setmode(g_proto, _O_BINARY);
    SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE));
    _setmode(_fileno(stdin), _O_BINARY);
    whisper_log_set(on_log, nullptr);

    std::vector<std::string> args;
    for (int i = 1; i < argc; i++)
        args.push_back(utf8(argv[i]));
    const bool gpu_check = args.size() == 1 && args[0] == "--gpu-check";
    if (!gpu_check && args.size() != 4) {
        send(0, FAILURE, text_body("CrispASR speech worker was started with the wrong arguments"));
        return 2;
    }
    const bool gpu = (gpu_check || args[2] == "1") &&
                     LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32) != nullptr;
    _putenv_s("GGML_DISABLE_VULKAN", gpu ? "" : "1");

    if (gpu_check) {
        uint32_t count = 0;
        int32_t type = 0;
        ggml_backend_reg_t reg = gpu ? ggml_backend_reg_by_name("Vulkan") : nullptr;
        if (reg)
            count = (uint32_t)ggml_backend_reg_dev_count(reg);
        if (count > 0)
            type = (int32_t)ggml_backend_dev_type(ggml_backend_reg_dev_get(reg, 0));
        std::string body;
        put(body, count);
        put(body, type);
        send(0, RESULT, body);
        return 0;
    }

    g_threads = atoi(args[3].c_str());
    try {
        send(0, RESULT, load_model(args[0], args[1], gpu));
    } catch (const std::exception& error) {
        send(0, FAILURE, text_body(error.what()));
        return 1;
    }

    Lane card;
    Lane live;
    card.start();
    live.start();
    for (;;) {
        uint32_t length = 0;
        if (!read_exact(reinterpret_cast<char*>(&length), sizeof(length)) || length < 5)
            break;
        Request request;
        request.storage.resize(((size_t)length + 3) / 4);
        request.size = length;
        if (!read_exact(reinterpret_cast<char*>(request.storage.data()), length))
            break;
        memcpy(&request.id, request.data(), sizeof(request.id));
        request.op = (uint8_t)request.data()[4];
        if (request.op == CANCEL || request.op == CONTINUE) {
            if (length != 9)
                break;
            uint32_t target = request.get<uint32_t>();
            if (request.op == CANCEL)
                g_cancelled = target;
            else
                g_query.compare_exchange_strong(target, 0);
            continue;
        }
        (request.op >= PK_LIVE_BEGIN && request.op <= PK_LIVE_FREE ? live : card).push(std::move(request));
    }
    g_stopping = true;
    card.close();
    live.close();
    if (g_live)
        crispasr_parakeet_live_free(g_live);
    if (g_whisper)
        whisper_free(g_whisper);
    if (g_parakeet)
        crispasr_parakeet_free(g_parakeet);
    if (g_cohere)
        crispasr_cohere_free(g_cohere);
    return 0;
}
