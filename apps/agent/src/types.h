#pragma once
// Общие типы разговора с моделью.

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "json.h"

namespace pa {

struct ToolCall {
    std::string id;
    std::string name;
    Json args = Json::object();
    std::string parse_error;  // не пусто — модель прислала аргументы, которые не разобрались
};

struct Message {
    std::string role;        // "user" | "assistant" | "tool"
    std::string content;     // текст без служебных тегов
    std::string thinking;    // размышления ассистента (только для показа)
    std::vector<ToolCall> tool_calls;  // у ассистента
    std::string tool_call_id;          // у результата инструмента
    std::string tool_name;
    bool is_error = false;
    bool synthetic = false;  // сообщение роли user вставила обвязка (напоминание, возврат приёмки), а не человек
    // То, что провайдер просит вернуть дословно: исходный текст ассистента в текстовом
    // протоколе инструментов либо массив блоков Anthropic (с подписями размышлений).
    std::string raw_text;
    Json raw_blocks;
    std::string raw_owner;  // тип провайдера, создавшего raw_*

    Json to_json() const;
    static Message from_json(const Json& j);
};

struct ToolSpec {
    std::string name;
    std::string description;
    Json schema = Json::object();  // JSON Schema объекта аргументов
};

struct Usage {
    long long prompt_tokens = 0;
    long long completion_tokens = 0;
    long long cached_tokens = 0;  // сколько токенов промпта сервер взял из кэша
    double ttft_ms = 0;           // до первого байта содержимого
    double total_ms = 0;
};

struct ChatRequest {
    std::string system;
    std::vector<Message> messages;
    std::vector<ToolSpec> tools;
    int max_tokens = 0;        // 0 — значение провайдера по умолчанию
    double temperature = -1;   // < 0 — не передавать
};

struct StreamCallbacks {
    std::function<void(const std::string&)> on_text;
    std::function<void(const std::string&)> on_thinking;
    // Модель начала вызов инструмента (имя уже известно, аргументы ещё идут).
    std::function<void(const std::string& name)> on_tool_start;
};

struct ChatResult {
    Message message;       // role = "assistant"
    Usage usage;
    std::string stop_reason;  // "stop" | "tool_calls" | "length" | "refusal" | ...
    std::string error;        // не пусто — запрос не удался
    bool cancelled = false;
    int http_status = 0;
};

struct ProviderConfig {
    std::string name;       // имя в конфиге: "local", "openai", ...
    std::string type;       // "openai" | "anthropic"
    std::string base_url;
    std::string api_key_env;   // имя переменной окружения с ключом; сам ключ в конфиг не пишется
    std::string tool_mode = "native";  // "native" | "text"
    std::string tool_result_role = "user";  // в текстовом режиме: роль сообщения с результатами
    std::string api_version;   // для anthropic; по умолчанию 2026-10-21
    bool prompt_cache = true;  // для anthropic: cache_control на запросе
    int max_tokens = 0;
    double temperature = -1;
    int context_window = 0;    // 0 — взять общее значение
    int first_byte_timeout_s = 120;  // сколько ждать начала ответа; дальше запрос повторяется
    int idle_timeout_s = 300;        // сколько ждать следующих байт уже начавшегося ответа
    Json extra_body;           // поля, добавляемые в тело запроса как есть
    Json headers;              // дополнительные заголовки
};

class Provider {
public:
    virtual ~Provider() = default;
    virtual ChatResult chat(const std::string& model, const ChatRequest& req, const StreamCallbacks& cb,
                            const std::atomic<bool>* cancel) = 0;
    virtual const ProviderConfig& config() const = 0;
};

std::unique_ptr<Provider> make_provider(const ProviderConfig& cfg);

}  // namespace pa
