#pragma once
// Снимки файлов для отката. Перед первой правкой файла в ходе его прежнее содержимое
// (или отметка «файла не было») сохраняется на диск. Откат хода возвращает все такие файлы
// побайтно. Изменения, сделанные командами оболочки, сюда не попадают.

#include <mutex>
#include <string>
#include <vector>

#include "json.h"
#include "util.h"

namespace pa {

class SnapshotStore {
public:
    SnapshotStore() = default;
    explicit SnapshotStore(const fs::path& dir) : dir_(dir) { load(); }

    void set_turn(int turn) { turn_ = turn; }
    int turn() const { return turn_; }

    // Вызывается перед каждой записью в файл.
    void before_write(const fs::path& abs) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string key = path_str(abs);
        for (auto& e : entries_)
            if (e.turn == turn_ && e.path == key) return;  // состояние на начало хода уже сохранено
        Entry e;
        e.turn = turn_;
        e.path = key;
        std::string data;
        std::error_code ec;
        e.existed = fs::is_regular_file(abs, ec) && read_file(abs, data);
        if (e.existed && !dir_.empty()) {
            e.blob = "blob_" + std::to_string(next_blob_++);
            write_file(dir_ / e.blob, data);
        } else if (e.existed) {
            e.mem = data;
        }
        entries_.push_back(e);
        save();
    }

    // Номер последнего хода, в котором были правки; -1, если таких нет.
    int last_turn_with_changes() const {
        int t = -1;
        for (auto& e : entries_) if (e.turn > t) t = e.turn;
        return t;
    }

    std::vector<std::string> files_changed_in(int turn) const {
        std::vector<std::string> out;
        for (auto& e : entries_) if (e.turn == turn) out.push_back(e.path);
        return out;
    }

    // Исходное состояние каждого файла, тронутого в сессии: самый ранний снимок по пути.
    struct Original {
        std::string path;
        bool existed = false;
        std::string data;
    };
    std::vector<Original> originals() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Original> out;
        for (auto& e : entries_) {
            bool seen = false;
            for (auto& o : out) if (o.path == e.path) { seen = true; break; }
            if (seen) continue;  // записи идут по времени: первая и есть самая ранняя
            Original o;
            o.path = e.path;
            o.existed = e.existed;
            if (e.existed) {
                o.data = e.mem;
                if (!e.blob.empty()) read_file(dir_ / e.blob, o.data);
            }
            out.push_back(std::move(o));
        }
        return out;
    }

    // Возвращает файлы хода к состоянию на его начало. restored — что восстановлено.
    bool undo_turn(int turn, std::vector<std::string>& restored, std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        bool ok = true;
        for (size_t i = entries_.size(); i-- > 0;) {
            Entry& e = entries_[i];
            if (e.turn != turn) continue;
            fs::path p = u8path(e.path);
            std::error_code ec;
            if (e.existed) {
                std::string data = e.mem;
                if (!e.blob.empty() && !read_file(dir_ / e.blob, data)) {
                    err = "не найден снимок файла " + e.path;
                    ok = false;
                    continue;
                }
                if (!write_file(p, data)) {
                    err = "не удалось записать " + e.path;
                    ok = false;
                    continue;
                }
            } else {
                fs::remove(p, ec);
            }
            if (!e.blob.empty()) fs::remove(dir_ / e.blob, ec);
            restored.push_back(e.path);
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
        }
        save();
        return ok;
    }

private:
    struct Entry {
        int turn = 0;
        std::string path;
        bool existed = false;
        std::string blob;  // имя файла со снимком
        std::string mem;   // снимок в памяти, если каталога нет
    };

    void save() {
        if (dir_.empty()) return;
        Json arr = Json::array();
        for (auto& e : entries_) {
            Json j = Json::object();
            j.set("turn", e.turn);
            j.set("path", e.path);
            j.set("existed", e.existed);
            j.set("blob", e.blob);
            arr.push(j);
        }
        Json root = Json::object();
        root.set("next_blob", next_blob_);
        root.set("entries", arr);
        write_file(dir_ / "journal.json", root.dump(1));
    }
    void load() {
        std::string text;
        Json root;
        if (dir_.empty() || !read_file(dir_ / "journal.json", text) || !Json::try_parse(text, root)) return;
        next_blob_ = static_cast<int>(root["next_blob"].as_int());
        for (auto& j : root["entries"].items()) {
            Entry e;
            e.turn = static_cast<int>(j["turn"].as_int());
            e.path = j["path"].as_str();
            e.existed = j["existed"].as_bool();
            e.blob = j["blob"].as_str();
            entries_.push_back(e);
        }
    }

    fs::path dir_;
    int turn_ = 0;
    int next_blob_ = 0;
    std::vector<Entry> entries_;
    mutable std::mutex mu_;
};

}  // namespace pa
