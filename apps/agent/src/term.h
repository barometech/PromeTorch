#pragma once
// Терминал: сырой режим, размер, вывод и разбор клавиш (последовательности VT, UTF-8, вставка).

#include <cstdint>
#include <string>

namespace pa {

struct Key {
    enum Type {
        None,
        Char,      // cp — символ
        Enter,
        Newline,   // Ctrl+J, Alt+Enter или перевод строки внутри вставленного текста
        Tab,
        ShiftTab,
        Backspace,
        Delete,
        Left,
        Right,
        Up,
        Down,
        Home,
        End,
        WordLeft,
        WordRight,
        Esc,
        CtrlC,
        CtrlD,
        CtrlL,
        CtrlA,
        CtrlE,
        CtrlK,
        CtrlU,
        CtrlW,
        CtrlO,
        Paste,     // text — вставленный текст
        Resize,
        Eof,
    };
    Type type = None;
    uint32_t cp = 0;
    std::string text;
};

// Разбор потока байт терминала в клавиши. Вынесен отдельно, чтобы проверяться тестами.
class KeyParser {
public:
    void feed(const char* data, size_t n) { buf_.append(data, n); }
    // Достаёт следующую клавишу. flush — больше байт пока не будет (одиночный ESC считать клавишей).
    bool next(Key& k, bool flush);
    bool empty() const { return buf_.empty(); }

private:
    std::string buf_;
    bool in_paste_ = false;
    std::string paste_;
};

class Terminal {
public:
    ~Terminal() { restore(); }
    // Переводит терминал в сырой режим. false — ввод или вывод не терминал.
    bool init(std::string& err);
    void restore();
    void size(int& cols, int& rows) const;
    void write(const std::string& s);
    // Ждёт клавишу не дольше timeout_ms. false — время вышло.
    bool read_key(Key& k, int timeout_ms);
    bool truecolor() const { return truecolor_; }
    bool rich_glyphs() const { return rich_glyphs_; }

private:
    bool fill(int timeout_ms);  // читает доступные байты в разборщик; false — ничего не пришло
    KeyParser parser_;
    bool active_ = false;
    bool truecolor_ = true;
    bool rich_glyphs_ = true;
    bool pending_resize_ = false;
    bool eof_ = false;
#ifdef _WIN32
    void* hin_ = nullptr;
    void* hout_ = nullptr;
    unsigned long old_in_ = 0, old_out_ = 0;
    unsigned old_cp_out_ = 0;
    uint32_t high_surrogate_ = 0;
#else
    struct Saved;
    Saved* saved_ = nullptr;
#endif
};

bool stdin_is_tty();
bool stdout_is_tty();

}  // namespace pa
