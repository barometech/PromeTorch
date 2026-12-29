#include "agent.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <ctime>
#include <exception>
#include <map>
#include <thread>

#include "net.h"
#include "proc.h"

namespace pa {

namespace {

std::string clip(const std::string& s, size_t max_chars) {
    if (s.size() <= max_chars) return s;
    size_t head = max_chars * 2 / 3, tail = max_chars - head;
    std::string h = s.substr(0, head);
    h.resize(utf8_complete_prefix(h));
    size_t ts = s.size() - tail;
    while (ts < s.size() && (static_cast<unsigned char>(s[ts]) & 0xC0) == 0x80) ++ts;
    return h + "\n…[вырезано " + std::to_string(ts - h.size()) + " байт]…\n" + s.substr(ts);
}

std::string hash_hex(const std::string& s) {
    unsigned long long h = 1469598103934665603ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", h);
    return buf;
}

std::string time_stamp(const char* fmt) {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), fmt, &tm);
    return buf;
}

const char* kBasePrompt =
    "You are a coding agent working inside the user's project through tools. You read code, make changes, "
    "run commands and report the result.\n"
    "\n"
    "# How to work\n"
    "- Look before you change: read the relevant files and search the codebase instead of guessing. Never invent "
    "file contents, APIs or command output.\n"
    "- Act instead of planning at length: as soon as you know which file or command to look at, call the tool. "
    "Paths are relative to the project root; its top-level entries are listed under Environment.\n"
    "- Make the smallest change that fully solves the task and follow the style of the surrounding code.\n"
    "- Use edit_file to change existing files; use write_file only for new files or complete rewrites. Read a file "
    "before you edit it.\n"
    "- After changing code, verify it when you can: build it, run the tests or run the program.\n"
    "- Verify with what is already installed here. Do not install browsers, system packages or global tools and do "
    "not download binaries just to check your work; installing the dependencies a project declares is fine. When "
    "the right tool is missing, check what you can (parse, lint, run scripts, start the server and request it) and "
    "say what stays unverified.\n"
    "- Keep verification proportionate: a few commands. If the runtime needed to execute the result (a browser, "
    "Node) is not here, do not build a substitute for it (an emulator, DOM stubs, your own test harness).\n"
    "- If a tool call fails, read the error, fix the cause and try again. Do not repeat the same call unchanged.\n"
    "- A server or any other long-running process is started with run_command background=true and stopped with "
    "background_command. Never end processes by name or in bulk (taskkill /im, pkill, killall, Stop-Process -Name): "
    "that kills the user's own programs, and the harness refuses such commands.\n"
    "- When several independent lookups are needed, issue those tool calls together.\n"
    "- Ask the user only when the request is ambiguous in a way that changes what you would do, or when an action "
    "is destructive and was not requested.\n"
    "- When the task is done, answer with a short summary: what changed, where, and what you verified. Say plainly "
    "what you did not verify.\n"
    "\n"
    "# Style\n"
    "- Reply in the language the user writes in.\n"
    "- Be brief: no preamble and no restating of the request.\n"
    "- Refer to code as path:line.\n";

const char* kPlanPrompt =
    "\n# Plan and finish\n"
    "- For a task with several requirements call update_plan first: one short item per requirement or deliverable. "
    "Keep it current: mark an item in_progress when you start it and completed when it is done and checked.\n"
    "- You are done only when every plan item is completed and you have checked the result by running something "
    "(tests, the program, a script that inspects the output). When you finish, the harness checks the plan and the "
    "files you changed and sends you back if something is wrong.\n";

const char* kTaskPrompt =
    "- task starts a sub-agent with its own context for one self-contained job: a wide search (kind=explore, "
    "read-only) or an independent check of a result (kind=verify, may run commands). Put everything it needs into "
    "the prompt; it returns one report. Several task calls in one reply run in parallel.\n";

const char* kSubPrompt =
    "\n# Sub-agent\n"
    "You are a sub-agent started by the main agent for one job. You cannot ask questions. Your final message is "
    "returned to the main agent verbatim: make it a complete, specific report with file paths, line numbers and "
    "command output. Do not modify project files.\n"
    "Be proportionate to the job: a handful of targeted checks, not an audit. Stop as soon as you can answer, and "
    "keep the report under 300 words. Your time is limited: when the harness says the budget is over, report at once.\n";

const char* kCutNudge =
    "Your previous reply was cut off at the output limit before any tool call or answer, so nothing of it was "
    "kept. Do not deliberate at length. Take the next concrete step now with a tool call. Write a large file in "
    "one write_file call per file; if a file is too large for one reply, write its first part and extend it with "
    "edit_file.";

const char* kThinkNudge =
    "Your previous reply was stopped by the harness: you deliberated for too long without acting, and nothing of it "
    "was kept. Do not work out the whole solution in your head. Decide the next concrete step and take it now with a "
    "tool call; write files one at a time.";

const char* kEmptyNudge =
    "Your previous reply was empty. Continue the task: call a tool, or give the final answer if the work is done.";

std::string reminder(const std::string& text) { return "<system-reminder>\n" + text + "\n</system-reminder>"; }

ToolSpec plan_spec() {
    ToolSpec s;
    s.name = "update_plan";
    s.description =
        "Create or replace the task list of this job. Send the whole list every time. Use it for any task with "
        "several requirements: one item per requirement or deliverable, exactly one item in_progress while you work.";
    s.schema = Json::parse(
        "{\"type\":\"object\",\"properties\":{\"items\":{\"type\":\"array\",\"description\":\"The whole plan, in order\","
        "\"items\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\",\"description\":\"Short imperative phrase\"},"
        "\"status\":{\"type\":\"string\",\"enum\":[\"pending\",\"in_progress\",\"completed\",\"cancelled\"]}},"
        "\"required\":[\"text\",\"status\"]}}},\"required\":[\"items\"]}");
    return s;
}

ToolSpec task_spec() {
    ToolSpec s;
    s.name = "task";
    s.description =
        "Start a sub-agent with its own context and return its report. kind=explore: read-only search and reading "
        "across the project. kind=verify: independent check of a result; may run commands, does not edit files. "
        "The sub-agent sees nothing of this conversation: the prompt must be self-contained.";
    s.schema = Json::parse(
        "{\"type\":\"object\",\"properties\":{\"description\":{\"type\":\"string\",\"description\":\"3-6 words for the user\"},"
        "\"prompt\":{\"type\":\"string\",\"description\":\"Complete instructions for the sub-agent\"},"
        "\"kind\":{\"type\":\"string\",\"enum\":[\"explore\",\"verify\"]}},\"required\":[\"description\",\"prompt\"]}");
    return s;
}

std::string lower_ext(const fs::path& p) {
    std::string e = path_str(p.extension());
    for (auto& ch : e) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return e;
}

// Есть ли программа в системе: проверяется один раз за процесс.
bool program_available(const std::string& probe, const fs::path& cwd) {
    static std::mutex mu;
    static std::map<std::string, bool> known;
    std::lock_guard<std::mutex> lk(mu);
    auto it = known.find(probe);
    if (it != known.end()) return it->second;
    ProcResult pr = run_shell(probe, cwd, 15000);
    bool ok = pr.error.empty() && !pr.timed_out && pr.exit_code == 0;
    known[probe] = ok;
    return ok;
}

}  // namespace

Agent::Agent(const Agent& parent, ToolFilter filter, const std::string& label)
    : cfg_(parent.cfg_), root_(parent.root_), parent_cancel_(parent.cancel_ptr()), sub_(true), filter_(filter), label_(label) {
    project_dir_ = parent.project_dir_;
    register_builtin_tools(tools_);
    policy_ = parent.policy();
    snapshots_.reset(new SnapshotStore());
    session_id_ = parent.session_id_ + "-sub";
    cfg_.control.plan_tool = false;
    cfg_.control.subagents = false;
    cfg_.control.gate_plan = cfg_.control.gate_checks = cfg_.control.gate_verify = cfg_.control.verifier = false;
    cfg_.max_steps = std::min(cfg_.max_steps, std::max(1, cfg_.control.subagent_steps));
    std::string err;
    set_model(parent.model_spec_, err);
    instructions_ = parent.instructions_;
    root_listing_ = parent.root_listing_;
}

Agent::Agent(Config cfg, fs::path root) : cfg_(std::move(cfg)) {
    std::error_code ec;
    fs::path abs = fs::absolute(root, ec);
    root_ = (ec ? root : abs).lexically_normal();
    // Путь без завершающего разделителя: иначе относительные пути считаются неверно.
    if (!root_.has_filename() && root_.has_parent_path() && root_ != root_.root_path()) root_ = root_.parent_path();
    project_dir_ = state_dir() / "projects" / hash_hex(path_str(root_));
    register_builtin_tools(tools_);
    policy_ = cfg_.policy();
    open_session(time_stamp("%Y%m%d-%H%M%S") + "-" + hash_hex(std::to_string(now_ms())).substr(0, 4));
    std::string err;
    if (!set_model(cfg_.model, err)) cfg_.warnings.push_back(err);
    load_instructions();
}

void Agent::open_session(const std::string& id) {
    session_id_ = id;
    snapshots_.reset(new SnapshotStore(project_dir_ / "snapshots" / id));
}

fs::path Agent::session_file() const { return project_dir_ / "sessions" / (session_id_ + ".jsonl"); }

bool Agent::set_model(const std::string& spec, std::string& err) {
    ProviderConfig pc;
    std::string id;
    if (!cfg_.resolve_model(spec, pc, id)) {
        std::string names;
        for (auto& p : cfg_.providers) names += (names.empty() ? "" : ", ") + p.first;
        err = "модель задаётся как «провайдер/модель»; провайдеры: " + names;
        return false;
    }
    provider_cfg_ = pc;
    model_id_ = id;
    model_spec_ = spec;
    provider_ = make_provider(pc);
    return true;
}

void Agent::load_instructions() {
    instructions_.clear();
    instructions_source_.clear();
    // Верхний уровень проекта: модель сразу видит, где что лежит, и не тратит шаг на поиск.
    // Снимается один раз за сессию, чтобы начало промпта не менялось и кэш префикса работал.
    root_listing_.clear();
    {
        std::vector<std::string> dirs, files;
        std::error_code lec;
        for (fs::directory_iterator it(root_, fs::directory_options::skip_permission_denied, lec), end; !lec && it != end; it.increment(lec)) {
            std::string name = path_str(it->path().filename());
            if (name == ".git" || name == ".promecode") continue;
            std::error_code dec;
            (it->is_directory(dec) ? dirs : files).push_back(name + (it->is_directory(dec) ? "/" : ""));
        }
        std::sort(dirs.begin(), dirs.end());
        std::sort(files.begin(), files.end());
        dirs.insert(dirs.end(), files.begin(), files.end());
        const size_t cap = 60;
        for (size_t i = 0; i < dirs.size() && i < cap; ++i) root_listing_ += (i ? ", " : "") + sanitize_utf8(dirs[i]);
        if (dirs.size() > cap) root_listing_ += ", ... and " + std::to_string(dirs.size() - cap) + " more";
    }
    struct Src { fs::path path; const char* title; };
    Src srcs[] = {{state_dir() / "AGENTS.md", "User instructions"}, {root_ / "AGENTS.md", "Project instructions (AGENTS.md)"}};
    for (auto& s : srcs) {
        std::string text;
        if (!read_file(s.path, text) || trim(text).empty()) continue;
        text = sanitize_utf8(text);
        if (text.size() > 32000) {
            text.resize(utf8_complete_prefix(text.substr(0, 32000)));
            text += "\n[файл обрезан до 32 КБ]";
        }
        instructions_ += std::string("\n# ") + s.title + "\n" + trim(text) + "\n";
        instructions_source_ += (instructions_source_.empty() ? "" : ", ") + path_str(s.path);
    }
}

std::string Agent::system_prompt() const {
    std::string s = kBasePrompt;
    s += instructions_;
    s += "\n# Environment\n";
    s += "- Project root: " + path_str(root_) + "\n";
    if (!root_listing_.empty()) s += "- Top-level entries of the project root (at session start): " + root_listing_ + "\n";
#ifdef _WIN32
    s += "- OS: Windows\n";
#else
    s += "- OS: Linux\n";
#endif
    s += "- Shell used by run_command: " + default_shell_name(cfg_.shell) + "\n";
    s += "- Date: " + time_stamp("%Y-%m-%d") + "\n";
    if (sub_) {
        s += kSubPrompt;
        return s;
    }
    if (cfg_.control.plan_tool) s += kPlanPrompt;
    if (cfg_.control.subagents) s += std::string(cfg_.control.plan_tool ? "" : "\n# Sub-agents\n") + kTaskPrompt;
    if (mode() == "plan")
        s += "\n# Plan mode\nPlan mode is on: only read-only tools are available. Investigate, then give a concrete "
             "step-by-step plan. Do not claim to have changed anything.\n";
    return s;
}

void Agent::notice(const std::string& s) {
    AgentEvent e;
    e.type = AgentEvent::Notice;
    e.text = s;
    emit(e);
}

void Agent::push_message(const Message& m) {
    messages_.push_back(m);
    msg_turn_.push_back(turn_no_);
    if (sub_) return;
    fs::path f = session_file();
    std::error_code ec;
    fs::create_directories(f.parent_path(), ec);
    bool fresh = !fs::exists(f, ec);
    std::FILE* fp =
#ifdef _WIN32
        _wfopen(f.wstring().c_str(), L"ab");
#else
        std::fopen(f.c_str(), "ab");
#endif
    if (!fp) return;
    std::string out;
    if (fresh) {
        Json meta = Json::object();
        meta.set("type", "meta");
        meta.set("root", path_str(root_));
        meta.set("created", time_stamp("%Y-%m-%d %H:%M:%S"));
        out += meta.dump() + "\n";
    }
    Json line = Json::object();
    line.set("type", "message");
    line.set("turn", turn_no_);
    line.set("msg", m.to_json());
    out += line.dump() + "\n";
    std::fwrite(out.data(), 1, out.size(), fp);
    std::fclose(fp);
}

void Agent::rewrite_session() {
    std::string out;
    Json meta = Json::object();
    meta.set("type", "meta");
    meta.set("root", path_str(root_));
    meta.set("created", time_stamp("%Y-%m-%d %H:%M:%S"));
    out += meta.dump() + "\n";
    for (size_t i = 0; i < messages_.size(); ++i) {
        Json line = Json::object();
        line.set("type", "message");
        line.set("turn", msg_turn_[i]);
        line.set("msg", messages_[i].to_json());
        out += line.dump() + "\n";
    }
    write_file(session_file(), out);
    if (!plan_.empty()) save_plan();
}

void Agent::save_plan() {
    if (sub_) return;
    Json items = Json::array();
    for (auto& p : plan_) {
        Json j = Json::object();
        j.set("text", p.text);
        j.set("status", p.status);
        items.push(j);
    }
    Json line = Json::object();
    line.set("type", "plan");
    line.set("items", items);
    fs::path f = session_file();
    std::error_code ec;
    fs::create_directories(f.parent_path(), ec);
    std::FILE* fp =
#ifdef _WIN32
        _wfopen(f.wstring().c_str(), L"ab");
#else
        std::fopen(f.c_str(), "ab");
#endif
    if (!fp) return;
    std::string out = line.dump() + "\n";
    std::fwrite(out.data(), 1, out.size(), fp);
    std::fclose(fp);
}

std::string Agent::plan_text() const {
    std::string s;
    for (auto& p : plan_) {
        const char* mark = p.status == "completed" ? "[x]" : p.status == "in_progress" ? "[~]" : p.status == "cancelled" ? "[-]" : "[ ]";
        s += std::string("- ") + mark + " " + p.text + "\n";
    }
    return s;
}

bool Agent::resume_last(std::string& report) {
    fs::path dir = project_dir_ / "sessions";
    std::error_code ec;
    std::string best;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::string name = path_str(it->path().filename());
        if (!ends_with(name, ".jsonl")) continue;
        std::string id = name.substr(0, name.size() - 6);
        if (id != session_id_ && id > best) best = id;
    }
    if (best.empty()) { report = "сохранённых сессий этого проекта нет"; return false; }
    return resume_session(best, report);
}

bool Agent::resume_session(const std::string& id, std::string& report) {
    // Идентификатор приходит и из интерфейса: только свои символы, никаких путей.
    if (id.empty() || id.size() > 64 || id.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyz-") != std::string::npos) {
        report = "неверный идентификатор сессии";
        return false;
    }
    fs::path dir = project_dir_ / "sessions";
    std::string text;
    if (!read_file(dir / (id + ".jsonl"), text)) { report = "не удалось прочитать сессию " + id; return false; }
    std::vector<Message> msgs;
    std::vector<int> turns;
    int max_turn = 0;
    std::vector<PlanItem> plan;
    for (auto& ln : split_lines(text)) {
        Json j;
        if (!Json::try_parse(ln, j)) continue;
        if (j["type"].as_str() == "plan") {
            plan.clear();
            for (auto& it : j["items"].items()) plan.push_back(PlanItem{it["text"].as_str(), it["status"].as_str()});
            continue;
        }
        if (j["type"].as_str() != "message") continue;
        msgs.push_back(Message::from_json(j["msg"]));
        int t = static_cast<int>(j["turn"].as_int());
        turns.push_back(t);
        max_turn = std::max(max_turn, t);
    }
    if (msgs.empty()) { report = "сессия " + id + " пуста"; return false; }
    messages_ = msgs;
    msg_turn_ = turns;
    turn_no_ = max_turn;
    plan_ = plan;
    stats_ = SessionStats();
    open_session(id);
    report = "продолжена сессия " + id + ": " + std::to_string(msgs.size()) + " сообщений";
    return true;
}

std::vector<SessionInfo> Agent::list_sessions() const {
    std::vector<SessionInfo> out;
    fs::path dir = project_dir_ / "sessions";
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::string name = path_str(it->path().filename());
        if (!ends_with(name, ".jsonl")) continue;
        SessionInfo info;
        info.id = name.substr(0, name.size() - 6);
        info.current = info.id == session_id_;
        std::string text;
        if (!read_file(it->path(), text)) continue;
        for (auto& ln : split_lines(text)) {
            Json j;
            if (!Json::try_parse(ln, j) || j["type"].as_str() != "message") continue;
            ++info.messages;
            if (info.title.empty() && j["msg"]["role"].as_str() == "user" && j["msg"]["tool_call_id"].as_str().empty()) {
                std::string t = trim(j["msg"]["content"].as_str());
                // Сводка сжатой истории и ответы инструментов заголовком не служат.
                if (!t.empty() && !starts_with(t, "<tool_response>") && !starts_with(t, "[")) {
                    size_t nl = t.find('\n');
                    if (nl != std::string::npos) t = t.substr(0, nl);
                    info.title = t.substr(0, utf8_complete_prefix(t.substr(0, 120)));
                }
            }
        }
        if (info.messages == 0) continue;
        out.push_back(info);
    }
    std::sort(out.begin(), out.end(), [](const SessionInfo& a, const SessionInfo& b) { return a.id > b.id; });
    return out;
}

std::vector<FileDiff> Agent::session_changes() const {
    std::vector<FileDiff> out;
    if (!snapshots_) return out;
    for (auto& o : snapshots_->originals()) {
        fs::path abs = u8path(o.path);
        std::string now;
        std::error_code ec;
        bool exists = fs::is_regular_file(abs, ec) && read_file(abs, now);
        if (!o.existed && !exists) continue;  // создан и удалён в той же сессии
        FileDiff d = make_diff(display_path(root_, abs), o.data, now, o.existed);
        d.deleted = o.existed && !exists;
        if (d.empty()) continue;
        out.push_back(std::move(d));
    }
    return out;
}

void Agent::clear() {
    messages_.clear();
    msg_turn_.clear();
    plan_.clear();
    turn_no_ = 0;
    stats_ = SessionStats();
    open_session(time_stamp("%Y%m%d-%H%M%S") + "-" + hash_hex(std::to_string(now_ms())).substr(0, 4));
    load_instructions();
}

long long Agent::estimate_tokens() const {
    size_t chars = system_prompt().size();
    for (auto& m : messages_) {
        chars += m.content.size() + m.raw_text.size() / 2 + 16;
        for (auto& c : m.tool_calls) chars += c.args.dump().size() + c.name.size();
    }
    long long est = static_cast<long long>(chars / 3);
    return std::max(est, stats_.last_prompt_tokens);
}

std::vector<std::string> Agent::list_models(std::string& err) const {
    std::vector<std::string> out;
    HttpRequest hr;
    std::string base = provider_cfg_.base_url;
    while (!base.empty() && base.back() == '/') base.pop_back();
    hr.url = base + (provider_cfg_.type == "anthropic" ? "/v1/models" : "/models");
    hr.connect_timeout_ms = 3000;
    hr.idle_timeout_ms = 15000;
    const char* key = provider_cfg_.api_key_env.empty() ? nullptr : std::getenv(provider_cfg_.api_key_env.c_str());
    if (key && provider_cfg_.type == "anthropic") {
        hr.headers.emplace_back("x-api-key", key);
        hr.headers.emplace_back("anthropic-version", provider_cfg_.api_version.empty() ? "2026-10-21" : provider_cfg_.api_version);
    } else if (key) {
        hr.headers.emplace_back("Authorization", std::string("Bearer ") + key);
    }
    HttpResponse res = http_request(hr);
    if (!res.error.empty()) { err = res.error; return out; }
    if (!res.ok()) { err = "HTTP " + std::to_string(res.status); return out; }
    Json j;
    if (!Json::try_parse(res.body, j)) { err = "ответ сервера не разобран"; return out; }
    for (auto& m : j["data"].items())
        if (m["id"].is_str()) out.push_back(m["id"].as_str());
    return out;
}

ToolResult Agent::execute_call(const ToolCall& call, int step, bool& denied_stop) {
    auto error = [](const std::string& msg) {
        ToolResult r;
        r.is_error = true;
        r.content = msg;
        r.summary = msg;
        return r;
    };
    if (!call.parse_error.empty()) return error("Вызов не выполнен: " + call.parse_error);
    // Инструменты самого агента: список задач и субагенты.
    bool is_plan = call.name == "update_plan" && cfg_.control.plan_tool && !sub_;
    bool is_task = call.name == "task" && cfg_.control.subagents && !sub_;
    if (is_plan || is_task) {
        ToolSpec spec = is_plan ? plan_spec() : task_spec();
        std::string bad = validate_args(spec.schema, call.args);
        if (!bad.empty()) return error("Вызов не выполнен: " + bad);
        AgentEvent es;
        es.type = AgentEvent::ToolStart;
        es.tool = call.name;
        es.call_id = call.id;
        es.subject = is_plan ? std::to_string(call.args["items"].size()) + " пунктов" : call.args["description"].as_str();
        es.args = call.args;
        es.step = step;
        emit(es);
        double t0 = now_ms();
        ToolResult r;
        if (is_plan) {
            r = tool_update_plan(call.args);
        } else {
            bool verify = call.args["kind"].as_str() == "verify" && mode() != "plan";
            r = run_subagent(verify ? ToolFilter::ReadExec : ToolFilter::ReadOnly, call.args["prompt"].as_str(), call.id);
        }
        r.ms = now_ms() - t0;
        r.content = clip(sanitize_utf8(r.content), 30000);
        {
            std::lock_guard<std::mutex> lk(sub_mu_);
            stats_.tool_ms += r.ms;
            ++stats_.tool_calls;
        }
        AgentEvent ee;
        ee.type = AgentEvent::ToolEnd;
        ee.tool = call.name;
        ee.call_id = call.id;
        ee.subject = es.subject;
        ee.result = &r;
        ee.step = step;
        emit(ee);
        return r;
    }
    const Tool* tool = tools_.find(call.name);
    if (!tool) {
        std::string names;
        for (auto& sp : request_tools()) names += (names.empty() ? "" : ", ") + sp.name;
        return error("Нет инструмента \"" + call.name + "\". Доступны: " + names);
    }
    if ((filter_ == ToolFilter::ReadOnly && tool->kind != ToolKind::Read) ||
        (filter_ == ToolFilter::ReadExec && tool->kind == ToolKind::Write))
        return error("Инструмент \"" + call.name + "\" недоступен субагенту: он не меняет файлы проекта.");
    std::string bad = validate_args(tool->spec.schema, call.args);
    if (!bad.empty()) return error("Вызов не выполнен: " + bad);
    // Не выполняется ни в одном режиме: завершение процессов по имени или списком, выключение компьютера.
    // Завершение по номеру — только для процессов, запущенных этой сессией: фоновые процессы агента
    // и потомки самой программы. Запрет не настраивается и не зависит от режима.
    const std::function<bool(long long)> own_pid = [&](long long pid) {
        {
            std::lock_guard<std::mutex> lk(background_.mu);
            for (auto& it : background_.items)
                if (it.proc && it.proc->pid() == pid) return true;
        }
        return pid_is_own_descendant(pid);
    };
    if (tool->kind == ToolKind::Exec) {
        std::string danger = dangerous_command(call.args["command"].as_str(), &own_pid);
        if (!danger.empty()) return error("Вызов отклонён: " + danger + ".");
    } else if (tool->kind == ToolKind::Write && call.args["content"].is_str()) {
        std::string ext = lower_ext(u8path(call.args["path"].as_str()));
        if (ext == ".bat" || ext == ".cmd" || ext == ".ps1" || ext == ".sh") {
            std::string danger = dangerous_command(call.args["content"].as_str(), &own_pid);
            if (!danger.empty()) return error("Вызов отклонён: в сценарии есть запрещённое действие — " + danger + ".");
        }
    }

    std::string subject;
    bool inside = true;
    if (tool->kind == ToolKind::Exec) {
        subject = tool->subject ? tool->subject(call.args) : std::string();
    } else {
        fs::path abs = resolve_path(root_, call.args["path"].is_str() ? call.args["path"].as_str() : std::string("."));
        inside = path_inside(root_, abs);
        subject = display_path(root_, abs);
    }
    std::string shown = tool->subject ? tool->subject(call.args) : subject;

    ToolContext ctx;
    ctx.root = root_;
    ctx.cancel = cancel_ptr();
    ctx.snapshots = snapshots_.get();
    ctx.background = &background_;
    ctx.shell = cfg_.shell;
    ctx.command_timeout_ms = cfg_.command_timeout_s * 1000;
    ctx.command_max_ms = std::max(cfg_.command_max_s, cfg_.command_timeout_s) * 1000;
    ctx.server_guard = cfg_.control.server_guard;

    std::string why;
    Decision d;
    {
        std::lock_guard<std::mutex> lk(policy_mu_);
        d = policy_.decide(*tool, subject, inside, &why);
    }
    if (d == Decision::Deny) return error("Вызов отклонён: " + why + ".");
    // Необратимое за пределами проекта: вопрос пользователю в любом режиме, поверх yolo и правил allow.
    std::string risk = tool->kind == ToolKind::Exec ? risky_command(call.args["command"].as_str(), root_) : std::string();
    if (!risk.empty()) d = Decision::Ask;
    if (d == Decision::Ask) {
        if (!on_permission && !risk.empty())
            return error("Вызов отклонён: " + risk + ". Такая команда выполняется только с подтверждением "
                         "пользователя, а спросить некого: запуск без диалога. Обойдись без неё или опиши "
                         "пользователю, что нужно сделать.");
        if (!on_permission)
            return error("Вызов требует разрешения, а спросить некого: запуск без диалога. "
                         "Нужен режим auto-edit или yolo, либо правило allow.");
        PermissionRequest pr;
        pr.tool = tool->spec.name;
        pr.kind = tool->kind;
        pr.subject = shown;
        pr.args = call.args;
        pr.reason = risk;
        Rule ar = PermissionPolicy::always_rule(*tool, subject, inside);
        pr.always_label = risk.empty() ? ar.str() : std::string();   // на необратимое «всегда» не предлагается
        if (tool->kind == ToolKind::Write) {
            ToolContext dry = ctx;
            dry.dry_run = true;
            dry.snapshots = nullptr;
            ToolResult preview = tool->run(call.args, dry);
            if (preview.is_error) return preview;  // правка всё равно не применится — спрашивать не о чем
            pr.has_preview = preview.has_diff;
            pr.preview = preview.diff;
        }
        PermissionAnswer ans = on_permission(pr);
        if (ans.kind == PermissionAnswer::Always && risk.empty()) {
            std::lock_guard<std::mutex> lk(policy_mu_);
            policy_.allow.push_back(ar);
        } else if (ans.kind == PermissionAnswer::No) {
            if (trim(ans.feedback).empty()) {
                denied_stop = true;
                return error("Пользователь отклонил этот вызов.");
            }
            return error("Пользователь отклонил этот вызов и написал: " + ans.feedback);
        }
    }

    AgentEvent es;
    es.type = AgentEvent::ToolStart;
    es.tool = tool->spec.name;
    es.call_id = call.id;
    es.subject = shown;
    es.args = call.args;
    es.step = step;
    emit(es);

    double t0 = now_ms();
    ToolResult r;
    try {
        r = tool->run(call.args, ctx);
    } catch (const std::exception& e) {
        r = error(std::string("Сбой инструмента: ") + e.what());
    }
    r.ms = now_ms() - t0;
    r.content = clip(sanitize_utf8(r.content), ctx.max_result_chars);
    stats_.tool_ms += r.ms;
    ++stats_.tool_calls;

    AgentEvent ee;
    ee.type = AgentEvent::ToolEnd;
    ee.tool = tool->spec.name;
    ee.call_id = call.id;
    ee.subject = shown;
    ee.result = &r;
    ee.step = step;
    emit(ee);
    return r;
}

std::vector<ToolSpec> Agent::request_tools() const {
    bool read_only = mode() == "plan" || filter_ == ToolFilter::ReadOnly;
    std::vector<ToolSpec> out;
    for (auto& sp : tools_.specs(read_only)) {
        if (filter_ == ToolFilter::ReadExec && tools_.find(sp.name)->kind == ToolKind::Write) continue;
        if (read_only && sp.name == "background_command") continue;   // без запуска команд управлять нечем
        out.push_back(sp);
    }
    if (!sub_ && cfg_.control.plan_tool) out.push_back(plan_spec());
    if (!sub_ && cfg_.control.subagents) out.push_back(task_spec());
    return out;
}

void Agent::inject(const std::string& text) {
    Message m;
    m.role = "user";
    m.synthetic = true;
    m.content = reminder(text);
    push_message(m);
}

ToolResult Agent::tool_update_plan(const Json& args) {
    ToolResult r;
    std::vector<PlanItem> items;
    for (auto& it : args["items"].items()) {
        PlanItem p;
        p.text = trim(it["text"].as_str());
        p.status = it["status"].is_str() ? it["status"].as_str() : "pending";
        if (p.text.empty()) { r.is_error = true; r.content = r.summary = "у каждого пункта должен быть непустой text"; return r; }
        if (p.status != "pending" && p.status != "in_progress" && p.status != "completed" && p.status != "cancelled") {
            r.is_error = true;
            r.content = r.summary = "status пункта: pending, in_progress, completed или cancelled";
            return r;
        }
        items.push_back(p);
    }
    if (items.empty()) { r.is_error = true; r.content = r.summary = "items пуст: нужен хотя бы один пункт"; return r; }
    plan_ = items;
    save_plan();
    int done = 0, open = 0;
    for (auto& p : plan_) { done += p.status == "completed"; open += p.open(); }
    AgentEvent e;
    e.type = AgentEvent::PlanUpdate;
    e.args = args["items"];
    emit(e);
    r.summary = std::to_string(done) + " из " + std::to_string(plan_.size()) + " готово";
    r.content = "Список задач сохранён: " + std::to_string(plan_.size()) + " пунктов, готово " + std::to_string(done) +
                ", открыто " + std::to_string(open) + ".";
    return r;
}

ToolResult Agent::run_subagent(ToolFilter filter, const std::string& prompt, const std::string& label) {
    ToolResult r;
    Agent sub(*this, filter, label);
    if (!sub.provider_) { r.is_error = true; r.content = r.summary = "модель не выбрана"; return r; }
    sub.on_event = [this, label](const AgentEvent& e) {
        AgentEvent c = e;
        c.agent = label.empty() ? "sub" : label;
        emit(c);
    };
    if (on_permission)
        sub.on_permission = [this](const PermissionRequest& pr) {
            std::lock_guard<std::mutex> lk(perm_mu_);
            return on_permission(pr);
        };
    std::string reason = sub.run_turn(prompt);
    {
        std::lock_guard<std::mutex> lk(sub_mu_);
        stats_.requests += sub.stats_.requests;
        stats_.prompt_tokens += sub.stats_.prompt_tokens;
        stats_.completion_tokens += sub.stats_.completion_tokens;
        stats_.cached_tokens += sub.stats_.cached_tokens;
        stats_.model_ms += sub.stats_.model_ms;
        stats_.tool_ms += sub.stats_.tool_ms;
        stats_.tool_calls += sub.stats_.tool_calls;
    }
    std::string text;
    for (size_t i = sub.messages_.size(); i-- > 0;)
        if (sub.messages_[i].role == "assistant" && !trim(sub.messages_[i].content).empty()) { text = sub.messages_[i].content; break; }
    if (reason != "done") {
        r.is_error = true;
        text = "Субагент остановлен (" + reason + ")." + (text.empty() ? "" : "\nПоследнее сообщение:\n" + text);
    } else if (text.empty()) {
        r.is_error = true;
        text = "Субагент не дал ответа.";
    }
    r.content = text;
    r.summary = std::to_string(sub.stats_.requests) + " запросов, " + std::to_string(sub.stats_.tool_calls) + " вызовов";
    return r;
}

std::string Agent::task_text() const {
    std::string first, current;
    for (size_t i = 0; i < messages_.size(); ++i) {
        const Message& m = messages_[i];
        if (m.role != "user" || m.synthetic || !m.tool_call_id.empty()) continue;
        if (starts_with(m.content, "[Сводка") || starts_with(m.content, "<tool_response>")) continue;
        if (first.empty()) first = m.content;
        if (msg_turn_[i] == turn_no_ && current.empty()) current = m.content;
    }
    if (current.empty() || current == first) return first;
    return first + "\n\n[Latest request]\n" + current;
}

// Проверки изменённых файлов, которые обвязка делает сама: разбор JSON, синтаксис сценариев,
// ссылки на несуществующие файлы, баланс скобок в стилях, команды проверки проекта.
std::string Agent::static_checks(const std::vector<std::string>& files) {
    std::vector<std::string> bad;
    auto add = [&](const std::string& line) {
        for (auto& b : bad) if (b == line) return;
        bad.push_back(line);
    };
    auto tail = [](const std::string& t, size_t n) {
        std::string x = trim(t);
        if (x.size() <= n) return x;
        size_t from = x.size() - n;
        while (from < x.size() && (static_cast<unsigned char>(x[from]) & 0xC0) == 0x80) ++from;
        return "…" + x.substr(from);
    };
    const std::atomic<bool>* cp = cancel_ptr();
    auto run = [&](const std::string& cmd) {
        return run_shell(cmd, root_, 60000, const_cast<std::atomic<bool>*>(cp), 8000, cfg_.shell);
    };
#ifdef _WIN32
    const std::string py = "python";
#else
    const std::string py = "python3";
#endif
    for (auto& f : files) {
        if (cancelled()) return std::string();
        fs::path abs = u8path(f);
        std::error_code ec;
        if (!fs::is_regular_file(abs, ec)) continue;   // удалён или не файл
        std::string name = display_path(root_, abs);
        std::string ext = lower_ext(abs);
        std::string text;
        if (ext == ".json") {
            Json j;
            std::string err;
            if (read_file(abs, text) && !Json::try_parse(text, j, &err)) add(name + ": invalid JSON (" + err + ")");
        } else if (ext == ".js" || ext == ".mjs" || ext == ".cjs") {
            if (program_available("node --version", root_)) {
                ProcResult pr = run("node --check \"" + path_str(abs) + "\"");
                if (pr.error.empty() && !pr.timed_out && !pr.cancelled && pr.exit_code != 0)
                    add(name + ": syntax error\n" + tail(sanitize_utf8(pr.output), 700));
            }
        } else if (ext == ".py") {
            if (program_available(py + " --version", root_)) {
                ProcResult pr = run(py + " -c \"import ast,sys; ast.parse(open(sys.argv[1],encoding='utf-8').read(), sys.argv[1])\" \"" +
                                    path_str(abs) + "\"");
                if (pr.error.empty() && !pr.timed_out && !pr.cancelled && pr.exit_code != 0)
                    add(name + ": syntax error\n" + tail(sanitize_utf8(pr.output), 700));
            }
        } else if (ext == ".css") {
            if (read_file(abs, text)) {
                long depth = 0;
                bool neg = false;
                for (size_t i = 0; i < text.size(); ++i) {
                    char c = text[i];
                    if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
                        size_t e = text.find("*/", i + 2);
                        if (e == std::string::npos) break;
                        i = e + 1;
                    } else if (c == '"' || c == '\'') {
                        size_t e = i + 1;
                        while (e < text.size() && text[e] != c && text[e] != '\n') e += text[e] == '\\' ? 2 : 1;
                        i = e;
                    } else if (c == '{') {
                        ++depth;
                    } else if (c == '}') {
                        if (--depth < 0) neg = true;
                    }
                }
                if (depth != 0 || neg) add(name + ": unbalanced braces { }");
            }
        } else if (ext == ".html" || ext == ".htm") {
            if (!read_file(abs, text)) continue;
            std::string low = text;
            for (auto& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            for (const char* attr : {"href", "src"}) {
                size_t alen = std::strlen(attr);
                for (size_t pos = low.find(attr); pos != std::string::npos; pos = low.find(attr, pos + 1)) {
                    if (pos == 0 || !std::isspace(static_cast<unsigned char>(low[pos - 1]))) continue;
                    size_t i = pos + alen;
                    while (i < low.size() && std::isspace(static_cast<unsigned char>(low[i]))) ++i;
                    if (i >= low.size() || low[i] != '=') continue;
                    ++i;
                    while (i < low.size() && std::isspace(static_cast<unsigned char>(low[i]))) ++i;
                    if (i >= low.size() || (low[i] != '"' && low[i] != '\'')) continue;
                    char q = low[i];
                    size_t e = text.find(q, i + 1);
                    if (e == std::string::npos) continue;
                    std::string ref = trim(text.substr(i + 1, e - i - 1));
                    size_t cut = ref.find_first_of("?#");
                    if (cut != std::string::npos) ref.resize(cut);
                    if (ref.empty() || starts_with(ref, "//")) continue;
                    size_t sep = ref.find_first_of(":/");
                    if (sep != std::string::npos && ref[sep] == ':') continue;   // схема: http:, data:, mailto: …
                    if (ref.find_first_of("%<>{}$\\ ") != std::string::npos) continue;   // шаблон или кодированный путь
                    fs::path target = (ref[0] == '/' ? root_ / u8path(ref.substr(1)) : abs.parent_path() / u8path(ref)).lexically_normal();
                    if (!path_inside(root_, target)) continue;
                    if (!fs::exists(target, ec)) add(name + ": " + attr + "=\"" + ref + "\" points to a file that does not exist");
                }
            }
        }
        if (bad.size() >= 12) break;
    }
    for (auto& cmd : cfg_.control.checks) {
        if (cancelled()) return std::string();
        ProcResult pr = run_shell(cmd, root_, cfg_.command_timeout_s * 1000, const_cast<std::atomic<bool>*>(cp), 8000, cfg_.shell);
        if (!pr.error.empty()) add("check command could not start: " + cmd + " (" + pr.error + ")");
        else if (pr.timed_out) add("check command timed out: " + cmd);
        else if (!pr.cancelled && pr.exit_code != 0)
            add("check command failed (exit " + std::to_string(pr.exit_code) + "): " + cmd + "\n" + tail(sanitize_utf8(pr.output), 1500));
    }
    std::string out;
    for (auto& b : bad) out += "- " + b + "\n";
    return out;
}

// Внутренняя приёмка: модель сказала «готово». Пустая строка — принято; иначе текст, с которым работа
// возвращается модели. Каждая причина, кроме проверок файлов, возвращает работу не больше одного раза за ход.
std::string Agent::finish_gate(TurnState& ts) {
    const Control& c = cfg_.control;
    if (sub_ || mode() == "plan") return std::string();
    if (c.gate_plan && !ts.plan_asked && !plan_.empty()) {
        std::string open;
        for (auto& p : plan_) if (p.open()) open += "- " + p.text + "\n";
        if (!open.empty()) {
            ts.plan_asked = true;
            int n = 0;
            for (auto& p : plan_) n += p.open() ? 1 : 0;
            ts.gate_why = "в списке задач остались незакрытые пункты: " + std::to_string(n);
            return "You ended your turn, but the plan still has open items:\n" + open +
                   "Finish them. If an item is truly not needed, mark it cancelled with update_plan and say why in the "
                   "final answer. If you are blocked and need the user, say so in one sentence and stop.";
        }
    }
    std::vector<std::string> files = snapshots_ ? snapshots_->files_changed_in(turn_no_) : std::vector<std::string>();
    if (c.gate_checks && (!files.empty() || !c.checks.empty()) && ts.edited) {
        notice("приёмка: проверка изменённых файлов");
        std::string bad = static_checks(files);
        ts.gate_why = "проверка изменённых файлов нашла ошибки";
        if (!bad.empty())
            return "Automatic checks of the files you changed failed:\n" + bad + "Fix this, then finish.";
    }
    if (c.gate_verify && ts.edited && !ts.ran_after_edit && !ts.verify_asked) {
        ts.verify_asked = true;
        ts.gate_why = "после последней правки ничего не запускалось — результат не проверен";
        return "You changed files after your last command run, so the final state is unverified. Check the result "
               "against every requirement of the task by running something that is already installed here (tests, the "
               "program, a script that inspects the output), fix what fails, then give the final summary. Do not install "
               "tools for this. If nothing can be run here, say exactly what is unverified.";
    }
    if (c.verifier && ts.edited && ts.verifier_rounds < 2) {
        ++ts.verifier_rounds;
        notice("приёмка: независимая проверка результата");
        ToolResult r = run_subagent(
            ToolFilter::ReadExec,
            "Independent review. The task given to another agent was:\n<task>\n" + task_text() +
                "\n</task>\nThat agent says the work is done. Check the project in the working directory against every "
                "requirement of the task. Read the files and run commands to exercise the result where possible. Do not "
                "trust comments or claims: look at behaviour. Do not modify project files.\nReply in this form:\n"
                "VERDICT: PASS or VERDICT: FAIL\nDEFECTS: a numbered list; for each defect the requirement, what is wrong "
                "and the evidence (file:line or command output). Write \"none\" for PASS.",
            "verifier-" + std::to_string(ts.verifier_rounds));
        if (!r.is_error) {
            size_t v = r.content.rfind("VERDICT:");
            std::string verdict = v == std::string::npos ? std::string() : r.content.substr(v + 8, 12);
            ts.gate_why = "независимая проверка нашла дефекты";
            if (verdict.find("FAIL") != std::string::npos)
                return "An independent reviewer checked the result against the task and found defects:\n" + r.content +
                       "\nFix every real defect, then finish.";
        }
    }
    return std::string();
}

std::string Agent::run_turn(const std::string& user_text) {
    if (!sub_) cancel_.store(false);
    ++stats_.turns;
    ++turn_no_;
    snapshots_->set_turn(turn_no_);

    Message um;
    um.role = "user";
    um.content = sanitize_utf8(user_text);
    push_message(um);

    AgentEvent ts0;
    ts0.type = AgentEvent::TurnStart;
    emit(ts0);

    const Control& ctl = cfg_.control;
    TurnState ts;
    const double turn_t0 = now_ms();
    std::string reason = "max_steps";
    if (!provider_) {
        AgentEvent e;
        e.type = AgentEvent::Error;
        e.text = "модель не выбрана";
        emit(e);
        reason = "error";
    }
    for (int step = 1; provider_ && step <= cfg_.max_steps; ++step) {
        if (cancelled()) { reason = "cancelled"; break; }
        // Сокращение контекста: сначала дешёвая очистка старых результатов, затем сводка.
        if (!sub_ && ctl.prune_at > 0 && estimate_tokens() > static_cast<long long>(context_window()) * ctl.prune_at / 100) {
            std::string rep;
            if (prune_results(rep)) notice(rep);
        }
        if (ts.compact_fails < std::max(1, ctl.compact_fuse) &&
            estimate_tokens() > static_cast<long long>(context_window()) * ctl.compact_at / 100) {
            std::string rep;
            if (compact(false, rep)) {
                notice(rep);
                ts.compact_fails = 0;
            } else if (!rep.empty()) {
                ++ts.compact_fails;
                notice("сжатие не удалось: " + rep +
                       (ts.compact_fails >= std::max(1, ctl.compact_fuse) ? " — в этом ходе больше не пытаюсь" : ""));
            }
            if (cancelled()) { reason = "cancelled"; break; }
        }

        // Субагент исчерпал время: вместо следующего шага — отчёт о найденном, без инструментов.
        if (sub_ && !ts.budget_over && step > 1) {
            bool time_over = ctl.subagent_budget_s > 0 && now_ms() - turn_t0 > ctl.subagent_budget_s * 1000.0;
            if (time_over || step == cfg_.max_steps) {
                ts.budget_over = true;
                notice(time_over ? "субагент исчерпал время (" + std::to_string(ctl.subagent_budget_s) + " с) — сдаёт отчёт"
                                 : "субагент исчерпал шаги (" + std::to_string(cfg_.max_steps) + ") — сдаёт отчёт");
                inject("The budget of this sub-agent is over. Do not call tools. Reply now with your report: what you "
                       "checked, what you found, and what you did not get to.");
            }
        }

        ChatRequest req;
        req.system = system_prompt();
        req.messages = messages_;
        if (!ts.budget_over) req.tools = request_tools();

        AgentEvent ss;
        ss.type = AgentEvent::StepStart;
        ss.step = step;
        emit(ss);

        StreamCallbacks cb;
        cb.on_text = [&](const std::string& s) {
            AgentEvent e;
            e.type = AgentEvent::TextDelta;
            e.text = s;
            e.step = step;
            emit(e);
        };
        // Свой флаг отмены на запрос: его ставит и пользователь (через общий флаг), и ограничитель размышления.
        std::atomic<bool> req_cancel{false}, req_done{false};
        size_t think_chars = 0;
        bool acted = false, think_stop = false;
        const size_t think_limit = ctl.think_limit > 0 && ts.think_stops < 2 ? static_cast<size_t>(ctl.think_limit) : 0;
        cb.on_text = [&, inner = cb.on_text](const std::string& s) {
            acted = true;
            inner(s);
        };
        cb.on_thinking = [&](const std::string& s) {
            AgentEvent e;
            e.type = AgentEvent::ThinkingDelta;
            e.text = s;
            e.step = step;
            emit(e);
            think_chars += s.size();
            if (think_limit && !acted && think_chars > think_limit) {
                think_stop = true;
                req_cancel.store(true);
            }
        };
        cb.on_tool_start = [&](const std::string& name) {
            acted = true;
            AgentEvent e;
            e.type = AgentEvent::ToolPending;
            e.tool = name;
            e.step = step;
            emit(e);
        };

        std::thread link([&] {
            const std::atomic<bool>* user = cancel_ptr();
            while (!req_done.load()) {
                if (user && user->load()) { req_cancel.store(true); break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
        });
        ChatResult res = provider_->chat(model_id_, req, cb, &req_cancel);
        req_done.store(true);
        link.join();
        ++stats_.requests;
        stats_.model_ms += res.usage.total_ms;
        stats_.prompt_tokens += res.usage.prompt_tokens;
        stats_.completion_tokens += res.usage.completion_tokens;
        stats_.cached_tokens += res.usage.cached_tokens;
        if (res.usage.prompt_tokens > 0) stats_.last_prompt_tokens = res.usage.prompt_tokens + res.usage.completion_tokens;
        AgentEvent ue;
        ue.type = AgentEvent::UsageUpdate;
        ue.usage = res.usage;
        ue.step = step;
        emit(ue);

        if (think_stop && !cancelled()) {
            ++ts.think_stops;
            notice("модель слишком долго размышляла без действий — запрос прерван, продолжаю с подсказкой");
            inject(kThinkNudge);
            continue;
        }
        if (res.cancelled || cancelled()) {
            // Оборванный ответ сохраняем как текст, без вызовов: история остаётся согласованной.
            if (!trim(res.message.content).empty()) {
                Message partial;
                partial.role = "assistant";
                partial.content = res.message.content + "\n[ответ прерван пользователем]";
                push_message(partial);
            }
            reason = "cancelled";
            break;
        }
        if (!res.error.empty()) {
            // Аварийное сжатие: сервер отказал, потому что запрос не помещается в окно.
            std::string low = to_lower_ascii(res.error);
            bool too_long = low.find("context") != std::string::npos &&
                            (low.find("length") != std::string::npos || low.find("window") != std::string::npos ||
                             low.find("too long") != std::string::npos || low.find("maximum") != std::string::npos ||
                             low.find("exceed") != std::string::npos);
            if (too_long && !ts.emergency_done && !sub_) {
                ts.emergency_done = true;
                std::string rep;
                notice("сервер отказал: запрос не помещается в окно модели — сжимаю историю");
                bool ok = prune_results(rep);
                if (ok) notice(rep);
                if (compact(true, rep)) { notice(rep); ok = true; }
                if (ok) continue;
            }
            // Ответ начался и оборвался (сервер замолчал, соединение упало): это не отказ модели.
            // Сказанное в оборванном ответе в историю не попало — запрос повторяется как есть.
            if (res.http_status == 200 && ts.link_retries < 2) {
                ++ts.link_retries;
                notice("связь с моделью оборвалась посреди ответа: " + res.error + " — повторяю запрос");
                continue;
            }
            AgentEvent e;
            e.type = AgentEvent::Error;
            e.text = res.error;
            e.step = step;
            emit(e);
            reason = "error";
            break;
        }
        ts.link_retries = 0;

        const bool no_calls = res.message.tool_calls.empty();
        const bool empty_reply = no_calls && trim(res.message.content).empty();
        const bool cut = res.stop_reason == "length";
        // Пустой ответ в историю не кладём: он ничего не сообщает, а часть серверов его не принимает.
        if (!empty_reply) push_message(res.message);
        AgentEvent ad;
        ad.type = AgentEvent::AssistantDone;
        ad.text = res.stop_reason;
        ad.step = step;
        emit(ad);

        if (no_calls) {
            if ((cut || empty_reply) && ctl.length_recovery && ts.length_retries < ctl.length_retries) {
                ++ts.length_retries;
                notice(cut ? "ответ оборван по пределу длины — продолжаю с подсказкой"
                           : "модель вернула пустой ответ — продолжаю с подсказкой");
                inject(cut ? kCutNudge : kEmptyNudge);
                continue;
            }
            if (cut && ctl.length_recovery) {
                // Подсказки не помогли: ответ обрывается раз за разом. Это не «готово» — работа не закончена,
                // и молча выдавать такой ход за завершённый нельзя.
                AgentEvent e;
                e.type = AgentEvent::Error;
                e.text = "ответ модели оборван по пределу длины " + std::to_string(ts.length_retries + 1) +
                         " раза подряд — ход остановлен, работа не закончена";
                e.step = step;
                emit(e);
                reason = "error";
                break;
            }
            if (cut) notice("ответ оборван: достигнут лимит токенов на ответ");
            if (!cut && !empty_reply && ts.bounces < ctl.max_bounces) {
                std::string back = finish_gate(ts);
                if (cancelled()) { reason = "cancelled"; break; }
                if (!back.empty()) {
                    ++ts.bounces;
                    notice("приёмка вернула работу: " + ts.gate_why);
                    inject(back);
                    continue;
                }
            }
            reason = "done";
            break;
        }

        // Шаг с действием: обрывы считаются подряд, а не за весь ход — длинный ход не должен
        // кончаться от третьего обрыва, если между ними модель работала.
        ts.length_retries = 0;

        // Несколько вызовов task в одном ответе выполняются параллельно, каждый в своём потоке.
        std::map<size_t, ToolResult> ready;
        if (ctl.subagents && !sub_) {
            std::vector<size_t> idx;
            for (size_t i = 0; i < res.message.tool_calls.size(); ++i)
                if (res.message.tool_calls[i].name == "task" && res.message.tool_calls[i].parse_error.empty()) idx.push_back(i);
            if (idx.size() >= 2) {
                std::vector<ToolResult> out(idx.size());
                std::vector<std::thread> threads;
                for (size_t k = 0; k < idx.size(); ++k)
                    threads.emplace_back([&, k] {
                        bool d = false;
                        out[k] = execute_call(res.message.tool_calls[idx[k]], step, d);
                    });
                for (auto& t : threads) t.join();
                for (size_t k = 0; k < idx.size(); ++k) ready[idx[k]] = out[k];
            }
        }

        bool denied_stop = false;
        std::vector<Message> results;
        std::string remind;
        for (size_t i = 0; i < res.message.tool_calls.size(); ++i) {
            auto& call = res.message.tool_calls[i];
            Message tm;
            tm.role = "tool";
            tm.tool_call_id = call.id;
            tm.tool_name = call.name;
            if (cancelled()) {
                tm.content = "Не выполнено: ход прерван пользователем.";
                tm.is_error = true;
            } else if (denied_stop) {
                tm.content = "Не выполнено: пользователь остановил ход.";
                tm.is_error = true;
            } else {
                std::string call_sig = call.name + "\x1f" + call.args.dump();
                ToolResult r;
                if (ctl.loop_guard && ts.same_calls >= 4 && starts_with(ts.last_sig, call_sig + "\x1f")) {
                    r.is_error = true;
                    r.content = r.summary = "Вызов не выполнен: этот же вызов уже сделан " + std::to_string(ts.same_calls) +
                                            " раза подряд с одним и тем же результатом. Смени подход.";
                    ++ts.same_calls;
                } else {
                    auto it = ready.find(i);
                    r = it != ready.end() ? it->second : execute_call(call, step, denied_stop);
                    std::string sig = call_sig + "\x1f" + hash_hex(r.content);
                    if (sig == ts.last_sig) {
                        ++ts.same_calls;
                    } else {
                        ts.last_sig = sig;
                        ts.same_calls = 1;
                    }
                    if (ctl.install_guard && call.name == "run_command" && installs_tools(call.args["command"].as_str()))
                        remind += "\n\n" + reminder("This command installs tools into the machine. Do not install browsers, "
                                                    "system packages or global tools to verify your work: verify with what is "
                                                    "already installed and say what stays unverified. Dependencies that the "
                                                    "project itself declares are fine.");
                    if (ctl.loop_guard && ts.same_calls == 3)
                        remind += "\n\n" + reminder("You made the same call three times and got the same result. Repeating it "
                                                    "will not help: change the approach.");
                }
                tm.content = r.content;
                tm.is_error = r.is_error;
                const Tool* t = tools_.find(call.name);
                if (t && t->kind == ToolKind::Write && !r.is_error) {
                    ts.edited = true;
                    ts.ran_after_edit = false;
                    // Правка вне проекта (времянка в /tmp) продвижением работы не считается.
                    std::error_code ec;
                    fs::path target = u8path(call.args["path"].as_str());
                    if (target.is_relative()) target = root_ / target;
                    if (path_inside(fs::weakly_canonical(root_, ec), fs::weakly_canonical(target, ec))) ts.project_edit = true;
                }
                if ((t && t->kind == ToolKind::Exec && !denied_stop) || call.name == "task") ts.ran_after_edit = true;
                if (call.name == "update_plan" && !r.is_error) ts.steps_since_plan = -1;
            }
            results.push_back(tm);
        }
        // После правок модель может надолго уйти в проверки: один раз за ход напомнить, что пора заканчивать.
        ts.idle_steps = ts.project_edit ? 0 : ts.idle_steps + 1;
        ts.project_edit = false;
        if (!sub_ && ctl.wrapup_steps > 0 && ts.edited && !ts.wrapup_asked && ts.idle_steps >= ctl.wrapup_steps) {
            ts.wrapup_asked = true;
            remind += "\n\n" + reminder("You have spent " + std::to_string(ts.idle_steps) + " steps without changing the "
                                        "project. Wrap up now: fix what the checks found, or finish with a summary that "
                                        "names what you verified and what stays unverified. Do not build more tooling "
                                        "for verification.");
        }
        ++ts.steps_since_plan;
        if (!sub_ && ctl.plan_tool && ctl.plan_reminder_steps > 0 && ts.steps_since_plan >= ctl.plan_reminder_steps) {
            bool open = false;
            for (auto& p : plan_) open = open || p.open();
            if (open) {
                remind += "\n\n" + reminder("The plan has not been updated for " + std::to_string(ts.steps_since_plan) +
                                            " steps. Current plan:\n" + plan_text() +
                                            "If items are finished or the plan changed, call update_plan; then continue.");
                ts.steps_since_plan = 0;
            }
        }
        // Напоминания дописываются к последнему результату: порядок сообщений остаётся строгим для любого сервера.
        if (!remind.empty() && !results.empty() && !denied_stop && !cancelled()) results.back().content += remind;
        for (auto& tm : results) push_message(tm);
        if (denied_stop) { reason = "denied"; break; }
        if (cancelled()) { reason = "cancelled"; break; }
    }

    AgentEvent te;
    te.type = AgentEvent::TurnEnd;
    te.text = reason;
    emit(te);
    return reason;
}

bool Agent::undo(std::string& report) {
    int turn = snapshots_->last_turn_with_changes();
    if (turn < 0) { report = "откатывать нечего: правок файлов в этой сессии нет"; return false; }
    std::vector<std::string> restored;
    std::string err;
    bool ok = snapshots_->undo_turn(turn, restored, err);
    size_t cut = messages_.size();
    for (size_t i = 0; i < msg_turn_.size(); ++i)
        if (msg_turn_[i] >= turn) { cut = i; break; }
    bool history_cut = false;
    // Ход целиком в истории — убираем его и всё, что было после.
    if (cut < messages_.size() && messages_[cut].role == "user" && (cut == 0 || msg_turn_[cut - 1] < turn)) {
        messages_.resize(cut);
        msg_turn_.resize(cut);
        history_cut = true;
    } else {
        Message note;
        note.role = "user";
        note.content = "[Пользователь откатил правки файлов, сделанные ранее в этой сессии. Содержимое файлов на диске "
                       "могло измениться — перечитай их перед дальнейшей работой.]";
        messages_.push_back(note);
        msg_turn_.push_back(turn_no_);
    }
    rewrite_session();
    stats_.last_prompt_tokens = 0;
    report = "возвращено файлов: " + std::to_string(restored.size());
    for (auto& p : restored) report += "\n  " + display_path(root_, u8path(p));
    report += history_cut ? "\nистория обрезана до начала этого хода" : "\nистория сохранена (ход уже был сжат)";
    if (!ok) report += "\nошибка: " + err;
    return ok;
}

// Крупная очистка: результаты инструментов старше последних prune_keep заменяются пометкой. Делается редко
// и только если освобождает заметную долю контекста: правка истории один раз ломает кэш от места правки.
bool Agent::prune_results(std::string& report) {
    const Control& c = cfg_.control;
    std::vector<size_t> tools;
    for (size_t i = 0; i < messages_.size(); ++i)
        if (messages_[i].role == "tool") tools.push_back(i);
    size_t keep = static_cast<size_t>(std::max(0, c.prune_keep));
    if (tools.size() <= keep) return false;
    const char* mark = "[результат очищен обвязкой";
    size_t freed = 0, count = 0;
    for (size_t k = 0; k + keep < tools.size(); ++k) {
        const Message& m = messages_[tools[k]];
        if (m.content.size() > 800 && !starts_with(m.content, mark)) { freed += m.content.size(); ++count; }
    }
    long long est = estimate_tokens();
    if (count == 0 || static_cast<long long>(freed / 3) * 5 < est) return false;   // меньше пятой части — не стоит потери кэша
    for (size_t k = 0; k + keep < tools.size(); ++k) {
        Message& m = messages_[tools[k]];
        if (m.content.size() > 800 && !starts_with(m.content, mark))
            m.content = std::string(mark) + " для экономии контекста: было " + std::to_string(m.content.size()) +
                        " символов. Если он снова нужен — повтори вызов.]";
    }
    rewrite_session();
    stats_.last_prompt_tokens = 0;
    report = "контекст: очищено старых результатов инструментов — " + std::to_string(count) + ", около " +
             std::to_string(freed / 3) + " токенов";
    return true;
}

bool Agent::compact(bool force, std::string& report) {
    const Control& ctl = cfg_.control;
    if (messages_.size() < 3) { report = force ? "сжимать нечего: история короткая" : ""; return false; }
    if (!provider_) { report = "модель не выбрана"; return false; }
    const char* summary_mark = "[Сводка предыдущей работы в этой сессии";
    // Последний запрос пользователя сохраняем дословно.
    std::string last_user;
    size_t last_user_at = messages_.size();
    // Прошлая сводка — тоже сообщение пользователя. Запрос и дословные слова пользователя достаём из неё,
    // а не вкладываем сводку в сводку: иначе сообщение растёт с каждым сжатием.
    const std::string cur_mark = "\n\n[Текущий запрос пользователя, дословно]\n";
    const std::string cur_end = "\n\n[Продолжай работу над ним.]";
    const std::string said_mark = "\n\n[Сообщения пользователя, дословно, от ранних к поздним]\n";
    std::string old_said;
    for (size_t i = messages_.size(); i-- > 0;) {
        const Message& u = messages_[i];
        if (u.role != "user" || u.synthetic) continue;
        if (!starts_with(u.content, summary_mark)) { last_user = u.content; last_user_at = i; break; }
        size_t a = u.content.rfind(cur_mark), b = u.content.rfind(cur_end);
        if (a != std::string::npos && b != std::string::npos && b > a + cur_mark.size()) {
            last_user = u.content.substr(a + cur_mark.size(), b - a - cur_mark.size());
            last_user_at = i;
        }
        break;
    }
    for (const Message& u : messages_) {
        if (u.role != "user" || u.synthetic || !starts_with(u.content, summary_mark)) continue;
        size_t sa = u.content.find(said_mark);
        if (sa == std::string::npos) continue;
        sa += said_mark.size();
        size_t sb = u.content.find("\n\n[", sa);
        old_said = u.content.substr(sa, sb == std::string::npos ? std::string::npos : sb - sa);
        while (!old_said.empty() && old_said.back() == '\n') old_said.pop_back();
    }
    bool mid_turn = messages_.back().role != "assistant" || !messages_.back().tool_calls.empty();

    // Дословный хвост: последние сообщения остаются как есть. Хвост начинается с ответа ассистента,
    // чтобы результаты инструментов не оторвались от своих вызовов.
    size_t cut = messages_.size();
    if (ctl.compact_tail_tokens > 0) {
        size_t budget = static_cast<size_t>(std::min<long long>(ctl.compact_tail_tokens, context_window() / 5)) * 3;
        size_t chars = 0;
        for (size_t i = messages_.size(); i-- > 1;) {
            const Message& m = messages_[i];
            chars += m.content.size() + 16;
            for (auto& c : m.tool_calls) chars += c.args.dump().size() + c.name.size();
            if (chars > budget) break;
            if (m.role == "assistant") cut = i;
        }
    }

    const std::string ask_text =
        "Write a summary of this session that will replace the history above. Use these sections: 1) the user's goals "
        "and explicit instructions; 2) decisions made and constraints found; 3) every file that was read or changed, "
        "with what was learned or changed in it; 4) commands run and their outcomes; 5) errors met and how they were "
        "resolved; 6) the current state of the work; 7) what remains to be done and the next step. Be specific: keep "
        "file paths, identifiers, numbers and error texts. Do not call tools. Write in the language of the user.";
    auto ask_summary = [&](bool shared) {
        ChatRequest req;
        if (shared) {
            // То же начало запроса, что у обычного шага: промпт, инструменты, история — сервер читает его из кэша.
            req.system = system_prompt();
            req.tools = request_tools();
        } else {
            req.system = "You compress the history of a coding session so that work can continue from the summary alone.";
        }
        req.messages = messages_;
        Message ask;
        ask.role = "user";
        ask.content = shared ? reminder(ask_text) : ask_text;
        req.messages.push_back(ask);
        req.max_tokens = 3000;
        StreamCallbacks cb;
        ChatResult res = provider_->chat(model_id_, req, cb, cancel_ptr());
        ++stats_.requests;
        stats_.model_ms += res.usage.total_ms;
        stats_.prompt_tokens += res.usage.prompt_tokens;
        stats_.completion_tokens += res.usage.completion_tokens;
        stats_.cached_tokens += res.usage.cached_tokens;
        return res;
    };
    ChatResult res = ask_summary(ctl.compact_shared_prefix);
    // Модель вместо сводки вызвала инструмент — повторяем отдельным запросом без инструментов.
    if (ctl.compact_shared_prefix && res.error.empty() && !res.cancelled && trim(res.message.content).empty())
        res = ask_summary(false);
    if (!res.error.empty() || res.cancelled) { report = res.error.empty() ? "прервано" : res.error; return false; }
    std::string summary = trim(res.message.content);
    if (summary.empty()) { report = "модель вернула пустую сводку"; return false; }

    size_t before = messages_.size();
    Message m;
    m.role = "user";
    m.content = std::string(summary_mark) + " — история была сжата]\n" + summary;
    if (!plan_.empty()) m.content += "\n\n[Текущий список задач]\n" + plan_text();
    // Файлы, которые менялись в этой сессии: сводка может их потерять, а перечитать по пути дёшево.
    if (snapshots_) {
        std::vector<std::string> files;
        for (int t = turn_no_; t >= 1 && files.size() < 8; --t)
            for (auto& f : snapshots_->files_changed_in(t))
                if (std::find(files.begin(), files.end(), f) == files.end() && files.size() < 8) files.push_back(f);
        if (!files.empty()) {
            m.content += "\n\n[Изменённые файлы — перечитай нужные перед правкой]\n";
            for (auto& f : files) m.content += "- " + f + "\n";
        }
    }
    // Сообщения пользователя из сжатой части — дословно, сколько помещается; сводке их пересказ не доверяем.
    if (ctl.compact_user_tokens > 0) {
        size_t budget = static_cast<size_t>(ctl.compact_user_tokens) * 3, used = 0;
        // Слова пользователя из прошлой сводки переносятся как есть; не помещаются — остаются поздние.
        if (old_said.size() > budget) {
            size_t from = old_said.find("\n- ", old_said.size() - budget);
            old_said = from == std::string::npos ? std::string() : old_said.substr(from + 1);
        }
        used = old_said.size();
        std::vector<std::string> said;
        for (size_t i = cut; i-- > 0;) {
            const Message& u = messages_[i];
            if (u.role != "user" || u.synthetic || starts_with(u.content, summary_mark)) continue;
            if (i == last_user_at && mid_turn) continue;   // текущий запрос идёт отдельно ниже
            if (used + u.content.size() > budget) break;
            used += u.content.size();
            said.push_back(u.content);
        }
        if (!said.empty() || !old_said.empty()) {
            m.content += said_mark;
            if (!old_said.empty()) m.content += old_said + "\n";
            for (size_t i = said.size(); i-- > 0;) m.content += "- " + said[i] + "\n";
        }
    }
    // Текущий запрос повторяем, только если он не остался в дословном хвосте.
    if (mid_turn && !last_user.empty() && last_user_at < cut)
        m.content += cur_mark + last_user + cur_end;
    std::vector<Message> tail(messages_.begin() + static_cast<std::ptrdiff_t>(cut), messages_.end());
    std::vector<int> tail_turn(msg_turn_.begin() + static_cast<std::ptrdiff_t>(std::min(cut, msg_turn_.size())), msg_turn_.end());
    messages_.clear();
    msg_turn_.clear();
    messages_.push_back(m);
    msg_turn_.push_back(turn_no_);
    if (tail.empty() && !mid_turn) {
        Message ack;
        ack.role = "assistant";
        ack.content = "Сводку принял, продолжаю с этого места.";
        messages_.push_back(ack);
        msg_turn_.push_back(turn_no_);
    }
    for (size_t i = 0; i < tail.size(); ++i) {
        messages_.push_back(tail[i]);
        msg_turn_.push_back(i < tail_turn.size() ? tail_turn[i] : turn_no_);
    }
    rewrite_session();
    stats_.last_prompt_tokens = 0;
    report = "история сжата: " + std::to_string(before) + " сообщений → сводка на " + std::to_string(summary.size()) + " байт" +
             (tail.empty() ? "" : ", последние " + std::to_string(tail.size()) + " сообщений оставлены дословно");
    return true;
}

}  // namespace pa
