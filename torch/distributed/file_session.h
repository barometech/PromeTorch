// ============================================================================
// file_session.h — per-run namespace for the file-based collectives
// ============================================================================
// FSDP (fsdp.h), ZeRO-3 (zero3.h), the 1F1B pipeline (pipeline_schedule.h) and
// the file-based tensor parallelism (nn/parallel/tensor_parallel.h) exchange
// data through files in a user supplied `sync_dir` (default under /dev/shm).
// File names only encode (param/stage, rank, generation), and generations
// restart from 0 in every process, so files left by an earlier job that used
// the same sync_dir (crashed, killed, or simply not cleaned up) were read as if
// they belonged to the current job — silently wrong parameters/activations.
//
// establish_file_session() runs a rendezvous that stale files cannot satisfy
// and returns a fresh directory <sync_dir>/s_<id> that is private to this run:
//
//   * every rank r > 0 publishes  hello_r<r>  = a fresh random 64-bit nonce;
//   * rank 0 draws the session id S, creates <sync_dir>/s_<S>/ and publishes
//     `session` = {S, nonce_1 .. nonce_{W-1}} (write tmp + rename);
//   * rank r accepts only a session that lists the nonce it generated in THIS
//     run (a stale session file cannot contain it) and answers ack_r<r> = S;
//   * rank 0 waits for W-1 acks carrying S. If a worker has not answered (rank 0
//     read a stale hello before the worker rewrote it) rank 0 re-reads the hello
//     files and republishes, until every rank acknowledged or the deadline.
//
// Every wait is bounded by `timeout_ms` of wall-clock time.
// Contract: two jobs must not use the same sync_dir at the same time.
// ============================================================================
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  include <direct.h>
#  include <io.h>
#  include <process.h>
#else
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace torch { namespace distributed { namespace file_session {

inline int this_pid() {
#if defined(_WIN32)
    return _getpid();
#else
    return (int)::getpid();
#endif
}

inline bool path_exists(const std::string& p) {
#if defined(_WIN32)
    return _access(p.c_str(), 0) == 0;
#else
    return ::access(p.c_str(), F_OK) == 0;
#endif
}

// mkdir -p (ignores EEXIST). Throws if the directory cannot be created.
inline void mkdir_p(const std::string& dir) {
    if (dir.empty() || path_exists(dir)) return;
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur += dir[i];
        if ((dir[i] == '/' || i + 1 == dir.size()) && cur.size() > 1) {
#if defined(_WIN32)
            _mkdir(cur.c_str());
#else
            ::mkdir(cur.c_str(), 0777);
#endif
        }
    }
    if (!path_exists(dir)) throw std::runtime_error("file_session: cannot create directory " + dir);
}

// Write `data` to `path` atomically (tmp file + rename). Throws on any failure.
inline void atomic_write(const std::string& path, const void* data, size_t bytes) {
    std::string tmp = path + ".tmp." + std::to_string(this_pid());
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("file_session: cannot open " + tmp);
    size_t w = bytes ? std::fwrite(data, 1, bytes, f) : 0;
    int cl = std::fclose(f);
    if (w != bytes || cl != 0) {
        std::remove(tmp.c_str());
        throw std::runtime_error("file_session: short write " + tmp);
    }
#if defined(_WIN32)
    std::remove(path.c_str());   // Windows rename does not replace
#endif
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        throw std::runtime_error("file_session: rename failed " + path);
    }
}

inline bool read_text(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[4096];
    size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    out.assign(buf, n);
    return true;
}

inline uint64_t fresh_nonce() {
    uint64_t v = 0;
    try {
        std::random_device rd;
        v = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    } catch (...) {}
    v ^= (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
    v ^= (uint64_t)this_pid() << 40;
    v ^= (uint64_t)(uintptr_t)&v;
    if (v == 0) v = 0x9E3779B97F4A7C15ULL;
    return v;
}

inline std::string hex64(uint64_t v) {
    char b[32]; std::snprintf(b, sizeof(b), "%016llx", (unsigned long long)v); return b;
}
inline bool parse_hex64(const std::string& s, uint64_t& v) {
    unsigned long long x = 0;
    if (std::sscanf(s.c_str(), "%16llx", &x) != 1) return false;
    v = (uint64_t)x; return true;
}

// Deadline helper based on steady_clock (never on the sum of sleep intervals).
struct Deadline {
    std::chrono::steady_clock::time_point end;
    explicit Deadline(int64_t timeout_ms)
        : end(std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 1)) {}
    bool expired() const { return std::chrono::steady_clock::now() >= end; }
};

inline void sleep_us(int us) { std::this_thread::sleep_for(std::chrono::microseconds(us > 0 ? us : 1)); }

// Returns "<base_dir>/s_<session id>" — a directory private to this run.
inline std::string establish_file_session(const std::string& base_dir, int rank, int world,
                                          int64_t timeout_ms, int poll_us = 1000) {
    if (world < 1 || rank < 0 || rank >= world)
        throw std::runtime_error("file_session: bad rank/world_size");
    mkdir_p(base_dir);
    if (world == 1) {
        std::string dir = base_dir + "/s_" + hex64(fresh_nonce());
        mkdir_p(dir);
        return dir;
    }
    const Deadline dl(timeout_ms);
    const std::string session_path = base_dir + "/session";
    auto hello_path = [&](int r) { return base_dir + "/hello_r" + std::to_string(r); };
    auto ack_path   = [&](int r) { return base_dir + "/ack_r" + std::to_string(r); };

    if (rank != 0) {
        const uint64_t mine = fresh_nonce();
        const std::string h = hex64(mine) + "\n";
        atomic_write(hello_path(rank), h.data(), h.size());
        while (true) {
            std::string txt;
            if (read_text(session_path, txt)) {
                // format: "<S> <W> <nonce_1> ... <nonce_{W-1}>"
                std::vector<std::string> tok;
                size_t i = 0;
                while (i < txt.size()) {
                    while (i < txt.size() && (txt[i] == ' ' || txt[i] == '\n')) ++i;
                    size_t j = i;
                    while (j < txt.size() && txt[j] != ' ' && txt[j] != '\n') ++j;
                    if (j > i) tok.push_back(txt.substr(i, j - i));
                    i = j;
                }
                uint64_t S = 0, n = 0;
                if ((int)tok.size() == world + 1 && parse_hex64(tok[0], S) &&
                    std::atoi(tok[1].c_str()) == world && parse_hex64(tok[1 + rank], n) && n == mine) {
                    const std::string a = hex64(S) + "\n";
                    atomic_write(ack_path(rank), a.data(), a.size());
                    const std::string dir = base_dir + "/s_" + hex64(S);
                    if (!path_exists(dir))
                        throw std::runtime_error("file_session: session directory missing: " + dir);
                    return dir;
                }
            }
            if (dl.expired())
                throw std::runtime_error("file_session: rank " + std::to_string(rank) +
                                         " timed out waiting for rank 0 in " + base_dir);
            sleep_us(poll_us);
        }
    }

    // ---- rank 0 ----
    const uint64_t S = fresh_nonce();
    const std::string dir = base_dir + "/s_" + hex64(S);
    mkdir_p(dir);
    std::vector<uint64_t> nonces((size_t)world, 0);
    auto read_hello = [&](int r, uint64_t& v) {
        std::string txt;
        return read_text(hello_path(r), txt) && parse_hex64(txt, v);
    };
    // 1) wait for every hello (stale ones included; they are filtered by the acks)
    for (int r = 1; r < world; ++r) {
        while (!read_hello(r, nonces[(size_t)r])) {
            if (dl.expired())
                throw std::runtime_error("file_session: rank 0 timed out waiting for rank " +
                                         std::to_string(r) + " to join in " + base_dir);
            sleep_us(poll_us);
        }
    }
    auto publish = [&]() {
        std::string s = hex64(S) + " " + std::to_string(world);
        for (int r = 1; r < world; ++r) s += " " + hex64(nonces[(size_t)r]);
        s += "\n";
        atomic_write(session_path, s.data(), s.size());
    };
    publish();
    // 2) wait for acks carrying S; republish when a hello changes
    std::vector<bool> acked((size_t)world, false);
    acked[0] = true;
    while (true) {
        bool all = true, changed = false;
        for (int r = 1; r < world; ++r) {
            if (acked[(size_t)r]) continue;
            std::string txt; uint64_t a = 0;
            if (read_text(ack_path(r), txt) && parse_hex64(txt, a) && a == S) { acked[(size_t)r] = true; continue; }
            all = false;
            uint64_t h = 0;
            if (read_hello(r, h) && h != nonces[(size_t)r]) { nonces[(size_t)r] = h; changed = true; }
        }
        if (all) break;
        if (changed) publish();
        if (dl.expired())
            throw std::runtime_error("file_session: rank 0 timed out waiting for acknowledgements in " + base_dir);
        sleep_us(poll_us);
    }
    // 3) every rank holds the session: remove the rendezvous files
    for (int r = 1; r < world; ++r) { std::remove(hello_path(r).c_str()); std::remove(ack_path(r).c_str()); }
    std::remove(session_path.c_str());
    return dir;
}

// Best-effort removal of an (already emptied) session directory.
inline void remove_dir_if_empty(const std::string& dir) {
#if defined(_WIN32)
    _rmdir(dir.c_str());
#else
    ::rmdir(dir.c_str());
#endif
}

}}}  // namespace torch::distributed::file_session
