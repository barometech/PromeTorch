#pragma once

// ============================================================================
// PromeServe — Model Manager
//
// Scans Ollama model directory, lists available models, manages loading/unloading.
// ============================================================================

#include "torch/io/gguf_model.h"
#include "torch/io/ollama.h"

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <mutex>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace promeserve {

namespace fs = std::filesystem;

struct ModelInfo {
    std::string name;         // e.g., "qwen3:4b"
    std::string family;       // e.g., "qwen3"
    std::string tag;          // e.g., "4b"
    std::string gguf_path;    // resolved blob path
    int64_t size_bytes = 0;   // file size
    std::string digest;       // sha256 digest from manifest

    // Populated after loading
    std::string architecture;
    int64_t param_count = 0;
    int64_t context_length = 0;

    std::string size_str() const {
        if (size_bytes >= 1024LL * 1024 * 1024) {
            return std::to_string(size_bytes / (1024LL * 1024 * 1024)) + " GB";
        } else if (size_bytes >= 1024LL * 1024) {
            return std::to_string(size_bytes / (1024LL * 1024)) + " MB";
        }
        return std::to_string(size_bytes) + " B";
    }
};

class ModelManager {
public:
    ModelManager() : use_cuda_(false), use_fp16_weights_(false) {}

    void set_device(const std::string& device) {
        use_cuda_ = (device == "cuda" || device == "gpu");
    }

    void set_use_fp16_weights(bool v) { use_fp16_weights_ = v; }
    // Ячейки батчевого декода: -1 — авто (16 на CUDA, выключено на процессоре,
    // где шаг не ускоряется), 0 — выключено, N — N ячеек на любом устройстве.
    void set_batch(int slots, int64_t ctx) {
        batch_slots_ = slots;
        batch_ctx_ = ctx;
    }
    bool use_fp16_weights() const { return use_fp16_weights_; }

    // ========================================================================
    // Scan Ollama model directory for available models
    // ========================================================================

    void scan_models() {
        std::lock_guard<std::mutex> lock(mutex_);
        models_.clear();

        std::string ollama_home;
        try {
            ollama_home = torch::io::ollama::get_ollama_home();
        } catch (...) {
            std::cerr << "[ModelManager] Could not determine Ollama home directory" << std::endl;
            return;
        }

#ifdef _WIN32
        std::string manifests_dir = ollama_home + "\\manifests\\registry.ollama.ai\\library";
#else
        std::string manifests_dir = ollama_home + "/manifests/registry.ollama.ai/library";
#endif

        std::error_code dir_ec;
        if (!fs::is_directory(fs::path(manifests_dir), dir_ec) || dir_ec) {
            std::cerr << "[ModelManager] Ollama manifests directory not found: " << manifests_dir << std::endl;
            return;
        }

        // Iterate model families (directories under library/). A filesystem
        // error (permissions, races with `ollama rm`) must not abort startup.
        try {
        for (auto& family_entry : fs::directory_iterator(manifests_dir)) {
            if (!family_entry.is_directory()) continue;
            std::string family_name = family_entry.path().filename().string();

            // Iterate tags (files under family/)
            for (auto& tag_entry : fs::directory_iterator(family_entry.path())) {
                if (!tag_entry.is_regular_file()) continue;
                std::string tag_name = tag_entry.path().filename().string();
                std::string full_name = family_name + ":" + tag_name;

                ModelInfo info;
                info.name = full_name;
                info.family = family_name;
                info.tag = tag_name;

                // Try to resolve GGUF path
                try {
                    info.gguf_path = torch::io::ollama::resolve_model(full_name);

                    // Get file size
                    if (fs::exists(info.gguf_path)) {
                        info.size_bytes = static_cast<int64_t>(fs::file_size(info.gguf_path));
                    }

                    // Read digest from manifest
                    std::ifstream mf(tag_entry.path().string());
                    if (mf) {
                        std::stringstream ss;
                        ss << mf.rdbuf();
                        info.digest = torch::io::ollama::find_model_digest(ss.str());
                    }
                } catch (...) {
                    // Skip models we can't resolve
                    continue;
                }

                models_[full_name] = info;

                // Add alias: family:latest -> family:latest (already there)
                // Also map bare family name to latest if tag is "latest"
                if (tag_name == "latest") {
                    models_[family_name] = info;
                    models_[family_name].name = family_name;
                }
            }
        }
        } catch (const std::exception& e) {
            std::cerr << "[ModelManager] scan error (partial list): " << e.what() << std::endl;
        }

        std::cout << "[ModelManager] Found " << list_models_locked().size() << " models" << std::endl;
    }

    // Internal: list with lock already held by caller.
    std::vector<ModelInfo> list_models_locked() const {
        std::vector<ModelInfo> result;
        std::map<std::string, bool> seen;
        for (auto& kv : models_) {
            if (kv.second.gguf_path.empty()) continue;
            if (seen.count(kv.second.gguf_path)) continue;
            seen[kv.second.gguf_path] = true;
            result.push_back(kv.second);
        }
        return result;
    }

    // ========================================================================
    // List available models (for GET /api/tags)
    // ========================================================================

    std::vector<ModelInfo> list_models() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<ModelInfo> result;
        // Deduplicate by gguf_path
        std::map<std::string, bool> seen;
        for (auto& kv : models_) {
            if (kv.second.gguf_path.empty()) continue;
            if (seen.count(kv.second.gguf_path)) continue;
            seen[kv.second.gguf_path] = true;
            result.push_back(kv.second);
        }
        return result;
    }

    // ========================================================================
    // Get model info
    // ========================================================================

    bool has_model(const std::string& name) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return models_.count(name) > 0;
    }

    ModelInfo get_model_info(const std::string& name) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = models_.find(name);
        if (it != models_.end()) return it->second;
        return ModelInfo{};
    }

    // ========================================================================
    // Load / unload model
    // ========================================================================

    // Returns a shared_ptr so the caller's copy keeps the model alive even if
    // another thread calls load_model()/unload_model() and resets the manager's
    // pointer while a request is mid-flight. Returning raw pointer here was
    // a UAF race: handlers hold the pointer across thousands of decode calls
    // with no lock, and a concurrent model swap would free the weights
    // underneath them.
    std::shared_ptr<torch::io::GGUFModel> get_loaded_model() {
        std::lock_guard<std::mutex> lock(mutex_);
        return loaded_model_;
    }

    std::string loaded_model_name() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return loaded_model_name_;
    }

    // True if `name` (registry name or the exact path/alias it was requested
    // with) is the currently loaded model.
    bool is_loaded(const std::string& name) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return loaded_model_ && (loaded_model_name_ == name || loaded_alias_ == name);
    }

    // Result of ensure_loaded(): NotFound → client error (404), Failed → the
    // model exists but could not be loaded (500). Never throws.
    enum class LoadStatus { Ok, NotFound, Failed };
    struct LoadResult {
        LoadStatus status = LoadStatus::Failed;
        std::string error;
        bool loaded_now = false;   // a (re)load happened in this call
        double load_ms = 0.0;      // wall time of that load
    };

    bool load_model(const std::string& name) {
        return ensure_loaded(name).status == LoadStatus::Ok;
    }

    // Load `name` unless it is already loaded.
    //
    // * No exception escapes: filesystem probes use error_code overloads (a
    //   path like "/root/x.gguf" or a 5000-char name used to throw
    //   filesystem_error out of the handler and std::terminate the server).
    // * The metadata mutex is NOT held while the (possibly minutes-long) load
    //   runs, so /api/tags, /api/show and loaded-model queries stay responsive;
    //   loads themselves are serialized by load_mutex_.
    LoadResult ensure_loaded(const std::string& name) {
        LoadResult res;
        std::lock_guard<std::mutex> load_lock(load_mutex_);
        if (is_loaded(name)) {
            res.status = LoadStatus::Ok;
            return res;
        }

        // Resolve path. [коллега] попросил поддержку direct GGUF путей:
        //   ./promeserve --model ~/gguf_models/qwen3-4b-Q4_K_M.gguf
        // Если строка похожа на путь (содержит '/' '\' или '.gguf') →
        // расширяем '~' и проверяем существование ПЕРВЫМ. Иначе → ollama.
        std::string gguf_path;
        const bool path_like = looks_like_path_(name);
        if (path_like) {
            std::string expanded = expand_tilde_(name);
            std::error_code ec;
            bool is_file = fs::is_regular_file(fs::path(expanded), ec);
            if (ec || !is_file) {
                std::cerr << "[ModelManager] GGUF file not found: " << expanded << std::endl;
                res.status = LoadStatus::NotFound;
                res.error = "model file not found";
                return res;
            }
            gguf_path = expanded;
        } else {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto it = models_.find(name);
                if (it != models_.end()) gguf_path = it->second.gguf_path;
            }
            if (gguf_path.empty()) {
                try {
                    gguf_path = torch::io::ollama::resolve_model(name);
                } catch (...) {
                    std::cerr << "[ModelManager] Model not found: " << name << std::endl;
                    res.status = LoadStatus::NotFound;
                    res.error = "model not found";
                    return res;
                }
            }
        }

        std::cout << "[ModelManager] Loading model: " << name << std::endl;
        auto t_start = std::chrono::high_resolution_clock::now();

        // Unload previous model first (memory for the new one). Requests that
        // still hold the old shared_ptr keep it alive until they finish.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            loaded_model_.reset();
            loaded_model_name_.clear();
            loaded_alias_.clear();
        }

        std::shared_ptr<torch::io::GGUFModel> model;
        try {
            model = std::make_shared<torch::io::GGUFModel>();
#ifdef PT_DEBUG_HTTP
            std::cerr << "[ModelManager] Loading GGUF: " << gguf_path << std::endl;
#endif
            model->load(gguf_path);
#ifdef PT_DEBUG_HTTP
            std::cerr << "[ModelManager] GGUF loaded. use_cuda_=" << use_cuda_
                      << " model->use_cuda_=" << model->use_cuda_
                      << " model->use_quant_gemv_=" << model->use_quant_gemv_
                      << " arch=" << model->config.architecture
                      << " layers=" << model->config.num_layers
                      << " hidden=" << model->config.hidden_size
                      << " vocab=" << model->config.vocab_size << std::endl;
#endif

#ifdef PT_USE_CUDA
            if (use_cuda_) {
                model->to_cuda();
                model->load_quantized_to_cuda();
                std::cout << "[ModelManager] Quantized weights loaded to GPU" << std::endl;
                if (use_fp16_weights_) {
                    bool ok = model->dequant_all_to_fp16();
                    std::cout << "[ModelManager] FP16 weights path: "
                              << (ok ? "ENABLED" : "FAILED / using quant fallback") << std::endl;
                }
            }
#endif
            {
                const int want = batch_slots_ < 0 ? (use_cuda_ ? 16 : 0) : batch_slots_;
                if (want > 0) {
                    const int got = model->batch_init(want, batch_ctx_);
                    std::cout << "[ModelManager] concurrent requests: "
                              << (got > 0 ? std::to_string(got) : std::string("1 (batching off)"))
                              << std::endl;
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "[ModelManager] Failed to load model: " << e.what() << std::endl;
            res.status = LoadStatus::Failed;
            res.error = std::string("failed to load model: ") + e.what();
            return res;
        } catch (...) {
            std::cerr << "[ModelManager] Failed to load model: unknown exception" << std::endl;
            res.status = LoadStatus::Failed;
            res.error = "failed to load model: unknown exception";
            return res;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            loaded_model_name_ = name;
            loaded_model_ = std::move(model);

            // Если модель пришла как файловый путь — регистрируем её в models_
            // под basename'ом без .gguf, чтобы /api/tags и UI её видели. [коллега]
            // попросил: --model ~/gguf_models/qwen3-4b-Q4_K_M.gguf должен
            // делать модель доступной в списке. Сам путь остаётся alias'ом —
            // повторный запрос по тому же пути не перезагружает модель.
            if (path_like) {
                ModelInfo info;
                std::string base = gguf_path;
                auto slash = base.find_last_of("/\\");
                if (slash != std::string::npos) base = base.substr(slash + 1);
                if (base.size() > 5 && base.substr(base.size() - 5) == ".gguf") {
                    base = base.substr(0, base.size() - 5);
                }
                info.name = base;
                info.family = base;
                info.tag = "local";
                info.gguf_path = gguf_path;
                std::error_code ec;
                auto sz = fs::file_size(fs::path(gguf_path), ec);
                if (!ec) info.size_bytes = static_cast<int64_t>(sz);
                models_[base] = info;
                loaded_model_name_ = base;  // показываем basename, не путь
                loaded_alias_ = name;
            }
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::cout << "[ModelManager] Model loaded in " << (ms / 1000.0) << "s" << std::endl;
        res.status = LoadStatus::Ok;
        res.loaded_now = true;
        res.load_ms = ms;
        return res;
    }

    void unload_model() {
        std::lock_guard<std::mutex> lock(mutex_);
        loaded_model_.reset();
        loaded_model_name_.clear();
        loaded_alias_.clear();
    }

private:
    static bool looks_like_path_(const std::string& s) {
        return s.find('/') != std::string::npos
            || s.find('\\') != std::string::npos
            || s.find(".gguf") != std::string::npos;
    }

    static std::string expand_tilde_(const std::string& p) {
        if (!p.empty() && p[0] == '~') {
            const char* home = std::getenv("HOME");
#ifdef _WIN32
            if (!home) home = std::getenv("USERPROFILE");
#endif
            if (home) return std::string(home) + p.substr(1);
        }
        return p;
    }

    std::map<std::string, ModelInfo> models_;
    std::shared_ptr<torch::io::GGUFModel> loaded_model_;
    std::string loaded_model_name_;
    std::string loaded_alias_;   // exact request string for path-loaded models
    bool use_cuda_;
    bool use_fp16_weights_;
    int batch_slots_ = -1;
    int64_t batch_ctx_ = 4096;
    mutable std::mutex mutex_;   // metadata: models_, loaded_* (short sections)
    std::mutex load_mutex_;      // serializes loads; never held by readers
};

}  // namespace promeserve
