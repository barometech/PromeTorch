// ============================================================================
// ddp.cpp — POSIX TCP implementation of DDP collectives (CPU/Elbrus-friendly)
// ============================================================================
#include "torch/distributed/ddp.h"

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "torch/csrc/autograd/autograd_meta.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <poll.h>
#include <sched.h>    // sched_yield for bounded-spin AllReduce
#include <sys/syscall.h>   // SYS_futex for futex-based barrier (Option F)
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>        // syscall()
// linux/futex.h would give us FUTEX_WAIT/WAKE, but we define them explicitly
// to avoid kernel-header collisions on older Elbrus LCC toolchains.
#ifndef FUTEX_WAIT
#  define FUTEX_WAIT  0
#endif
#ifndef FUTEX_WAKE
#  define FUTEX_WAKE  1
#endif
#ifndef FUTEX_PRIVATE_FLAG
#  define FUTEX_PRIVATE_FLAG 128
#endif
#if !defined(SYS_futex) && defined(__NR_futex)
#  define SYS_futex __NR_futex
#endif
#endif

#if defined(_WIN32)
  // Stubs so the file at least parses on Windows. Real DDP runs on POSIX.
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #pragma comment(lib, "Ws2_32.lib")
  using ssize_t = long long;
  static int close_sock(int fd) { return ::closesocket((SOCKET)fd); }
  static int set_reuseaddr(int fd) {
      char yes = 1;
      return ::setsockopt((SOCKET)fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  }
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <sys/socket.h>
  #include <sys/time.h>
  #include <sys/types.h>
  #include <sys/mman.h>
  #include <fcntl.h>
  #include <unistd.h>
  static int close_sock(int fd) { return ::close(fd); }
  static int set_reuseaddr(int fd) {
      int yes = 1;
      return ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  }
#endif

namespace torch {
namespace distributed {

// ============================================================================
// Singleton state
// ============================================================================
namespace {

// ----------------------------------------------------------------------------
// Shared-memory AllReduce layout.
//
// On Linux only. Triggered when env PT_DDP_SHM=1 on RANK 0 (rank 0 tells the
// workers over TCP whether SHM is used, so ranks can never disagree). Bypasses
// the TCP socket path for small-payload frequent AllReduces (LLM-inference hot
// loop — 10 KB × dozens of times per token). TCP loopback syscall overhead
// dominates; mmap'd /dev/shm avoids kernel copies and goes straight to
// cache-coherent shared memory.
//
// File layout (mmap over /dev/shm/prometorch_ddp_<master_port>):
//   [0        .. 4096]      header (ShmHeader below): magic, world_size,
//                           generation (futex word), abort code, session nonce,
//                           arrived[]/departed[] counters (indexed gen % 16),
//                           per-rank element count + collective kind posted
//                           for the current collective (validated before use).
//   [4096    .. 4096+N]      rank 0 slot == shared sum slot
//   [4096+N  .. 4096+2N]     rank 1's payload deposit slot
//   ...                      rank r slot at 4096 + r*N
//
// N = kShmSlotSize (1 MB).
//
// Session safety: rank 0 unlinks any segment left by a crashed job, creates a
// fresh one (O_EXCL) and only then acknowledges the workers over TCP, sending
// the segment's random nonce; a worker attaches only to a segment carrying that
// nonce. Stale segments can therefore never be read.
//
// Failure handling: every wait is bounded by DDPConfig::timeout_sec (the same
// budget the TCP path uses as SO_RCVTIMEO); while waiting, the TCP connections
// are probed so that a dead peer is detected within ~20 ms; the first rank that
// fails publishes abort_code and every other rank throws instead of waiting.
// ----------------------------------------------------------------------------

#if !defined(_WIN32)
static constexpr size_t kShmHeaderSize = 4096;
// 1 MB per slot — covers a full vocab=152k FP32 logits block (608 KB) needed
// for split+AllReduce output projection in TP mode. Previously 256 KB.
// Cost: 1 MB × world_size = ~5 MB of /dev/shm mmap per TP session.
static constexpr size_t kShmSlotSize   = 1024 * 1024;
static constexpr uint32_t kShmMagic    = 0x32534450u; // "PDS2" (layout v2)

enum : uint32_t { kKindAllReduce = 1, kKindAllGather = 2 };
enum : uint32_t { kAbortNone = 0, kAbortMismatch = 1, kAbortTimeout = 2, kAbortPeerDead = 3 };

struct ShmHeader {
    uint32_t magic;
    uint32_t world_size;
    uint32_t generation;        // incremented per collective (futex word)
    uint32_t abort_code;        // kAbort*; set once by the first failing rank
    uint64_t nonce;             // session nonce, sent by rank 0 over TCP
    uint32_t abort_rank;
    uint32_t _pad;
    std::atomic<uint32_t> arrived[16];  // up to 16 ranks
    std::atomic<uint32_t> departed[16];
    // Description of the collective each rank posted (own cache line per rank:
    // written only by its owner, read by the validating ranks after arrival).
    struct alignas(64) RankMeta {
        uint64_t numel;
        uint32_t kind;
    } meta[16];
};
static_assert(sizeof(ShmHeader) < kShmHeaderSize, "ShmHeader fits in header");

// Layout helpers
static inline char* shm_sum_slot(char* base) {
    return base + kShmHeaderSize;  // shared sum region
}
static inline char* shm_rank_slot(char* base, int rank) {
    // rank 0 = sum slot, rank r>0 = its deposit slot
    // Layout: [hdr][sum N bytes][rank1 N][rank2 N][rank3 N]...
    return base + kShmHeaderSize + (size_t)(rank) * kShmSlotSize;
}

static inline size_t shm_total_size(int world_size) {
    return kShmHeaderSize + (size_t)(world_size) * kShmSlotSize;
}
#endif

struct PGState {
    std::mutex             mu;
    bool                   initialized = false;
    int                    rank        = 0;
    int                    world_size  = 1;
    int                    timeout_sec = 300;
    // On rank 0: peers_[r] = socket to rank r (peers_[0] unused).
    // On rank r>0: peers_[0] = socket to rank 0; other slots unused.
    std::vector<int>       peers;
    std::vector<char>      io_buf;        // scratch for send/recv

    // Shared-memory backend state (Linux only)
    bool     shm_enabled = false;
    void*    shm_base    = nullptr;
    size_t   shm_size    = 0;
    int      shm_fd      = -1;
    std::string shm_path;
    uint32_t shm_gen     = 0;   // local counter (matched with header->generation)
    bool     shm_broken  = false;   // a collective failed: the group is unusable

    // Futex-based barrier mode (Option F step 5). Gated by PT_DDP_FUTEX=1 on
    // rank 0 (propagated to workers). When enabled, SHM wait loops call
    // futex(FUTEX_WAIT) after bounded-spin instead of sched_yield. Eliminates
    // the 1 ms scheduler-tick wake latency that showed up as 375 μs median
    // straggler wait on Elbrus (Agent 9).
    bool     shm_use_futex = false;

    // Pending split-collective state for async all_gather (Option F Step 4).
    // Stores the generation + payload info captured by all_gather_post, so
    // that all_gather_wait can complete the collective without re-passing
    // parameters. Single-slot (no nested posts) — throws on double-post.
    struct PendingGather {
        float*   data = nullptr;
        int64_t  per_rank_count = 0;
        uint32_t gen = 0;
        bool     active = false;
    } pending_gather;
};

PGState& pg() {
    static PGState s;
    return s;
}

// ----------------------------------------------------------------------------
// Endian helpers (8-byte size prefix is big-endian on the wire)
// ----------------------------------------------------------------------------
void pack_u64_be(uint64_t v, unsigned char out[8]) {
    for (int i = 0; i < 8; ++i) out[7 - i] = (unsigned char)((v >> (i * 8)) & 0xFF);
}
uint64_t unpack_u64_be(const unsigned char in[8]) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | (uint64_t)in[i];
    return v;
}

// ----------------------------------------------------------------------------
// Robust send/recv (loop until N bytes or error). EINTR is retried: with
// SO_RCVTIMEO set, Linux does not restart socket calls interrupted by a signal
// handler even with SA_RESTART, so any benign signal (SIGCHLD, profiler, timer)
// used to abort the collective.
// ----------------------------------------------------------------------------
bool send_all(int fd, const void* buf, size_t n) {
    const char* p = (const char*)buf;
    size_t left = n;
    while (left > 0) {
#if defined(_WIN32)
        int chunk = (int)(left > (1u << 20) ? (1u << 20) : left);
        int got = ::send((SOCKET)fd, p, chunk, 0);
#else
        ssize_t got = ::send(fd, p, left, MSG_NOSIGNAL);
        if (got < 0 && errno == EINTR) continue;
#endif
        if (got <= 0) return false;
        p    += got;
        left -= (size_t)got;
    }
    return true;
}

bool recv_all(int fd, void* buf, size_t n) {
    char* p = (char*)buf;
    size_t left = n;
    while (left > 0) {
#if defined(_WIN32)
        int chunk = (int)(left > (1u << 20) ? (1u << 20) : left);
        int got = ::recv((SOCKET)fd, p, chunk, 0);
#else
        ssize_t got = ::recv(fd, p, left, 0);
        if (got < 0 && errno == EINTR) continue;
#endif
        if (got <= 0) return false;
        p    += got;
        left -= (size_t)got;
    }
    return true;
}

bool send_msg(int fd, const void* buf, size_t n) {
    unsigned char hdr[8];
    pack_u64_be((uint64_t)n, hdr);
    if (!send_all(fd, hdr, 8)) return false;
    if (n == 0) return true;
    return send_all(fd, buf, n);
}

// Receives one framed message of exactly expect_n bytes. Throws on a size
// mismatch (ranks passed tensors of different sizes); returns false on socket
// errors/EOF/timeouts.
bool recv_msg(int fd, void* buf, size_t expect_n, const char* what, int peer) {
    unsigned char hdr[8];
    if (!recv_all(fd, hdr, 8)) return false;
    uint64_t got = unpack_u64_be(hdr);
    if (got != expect_n) {
        throw std::runtime_error(std::string(what) + ": rank " + std::to_string(peer) + " sent " +
                                 std::to_string(got) + " bytes, this rank expects " +
                                 std::to_string(expect_n) + " (tensor sizes differ between ranks)");
    }
    if (expect_n == 0) return true;
    return recv_all(fd, buf, expect_n);
}

void set_socket_timeout(int fd, int seconds) {
#if defined(_WIN32)
    DWORD ms = (DWORD)seconds * 1000;
    ::setsockopt((SOCKET)fd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&ms, sizeof(ms));
    ::setsockopt((SOCKET)fd, SOL_SOCKET, SO_SNDTIMEO, (const char*)&ms, sizeof(ms));
#else
    struct timeval tv;
    tv.tv_sec  = seconds;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

void enable_tcp_nodelay(int fd) {
#if defined(TCP_NODELAY)
    int yes = 1;
#if defined(_WIN32)
    ::setsockopt((SOCKET)fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&yes, sizeof(yes));
#else
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
#endif
#endif
}

#if defined(_WIN32)
struct WinsockInit {
    WinsockInit() { WSADATA d; ::WSAStartup(MAKEWORD(2, 2), &d); }
    ~WinsockInit(){ ::WSACleanup(); }
};
WinsockInit g_wsa_init;
#endif

#if !defined(_WIN32)
using Clock = std::chrono::steady_clock;

int ms_left(Clock::time_point deadline) {
    auto d = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    return d <= 0 ? 0 : (d > 1000000 ? 1000000 : (int)d);
}

void set_nonblocking(int fd, bool on) {
    int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl < 0) return;
    ::fcntl(fd, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
}

// Non-blocking connect bounded by timeout_ms; returns a blocking socket or -1.
int connect_with_timeout(const sockaddr_in& addr, int timeout_ms, int& err) {
    int fd = (int)::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { err = errno; return -1; }
    set_nonblocking(fd, true);
    int rc = ::connect(fd, (const sockaddr*)&addr, sizeof(addr));
    if (rc != 0 && errno != EINPROGRESS) { err = errno; ::close(fd); return -1; }
    if (rc != 0) {
        pollfd p{fd, POLLOUT, 0};
        int n;
        do { n = ::poll(&p, 1, timeout_ms); } while (n < 0 && errno == EINTR);
        if (n <= 0) { err = (n == 0) ? ETIMEDOUT : errno; ::close(fd); return -1; }
        int soerr = 0; socklen_t len = sizeof(soerr);
        ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &len);
        if (soerr != 0) { err = soerr; ::close(fd); return -1; }
    }
    set_nonblocking(fd, false);
    return fd;
}

uint64_t fresh_nonce() {
    uint64_t v = 0;
    try { std::random_device rd; v = ((uint64_t)rd() << 32) ^ (uint64_t)rd(); } catch (...) {}
    v ^= (uint64_t)Clock::now().time_since_epoch().count();
    v ^= (uint64_t)::getpid() << 40;
    return v ? v : 0x9E3779B97F4A7C15ULL;
}

void close_all_peers(PGState& s) {
    for (int& fd : s.peers) { if (fd >= 0) close_sock(fd); fd = -1; }
}
#endif

}  // anonymous namespace

// ============================================================================
// init_process_group / destroy_process_group
// ============================================================================
#if !defined(_WIN32)
namespace {

// Creates a fresh SHM segment (rank 0). Returns false (and TCP is used by
// every rank) if the segment cannot be created.
bool shm_create(PGState& s, const DDPConfig& cfg, uint64_t nonce) {
    std::string path = "/dev/shm/prometorch_ddp_" + std::to_string(cfg.master_port);
    size_t total = shm_total_size(cfg.world_size);
    // A segment with this name can only be left by an earlier job on the same
    // master port (we own the port now): remove it, never reuse it.
    ::unlink(path.c_str());
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "[DDP] SHM disabled: cannot create %s (%s); using TCP\n",
                     path.c_str(), std::strerror(errno));
        return false;
    }
    if (::ftruncate(fd, (off_t)total) != 0) {
        std::fprintf(stderr, "[DDP] SHM disabled: ftruncate %s failed; using TCP\n", path.c_str());
        ::close(fd); ::unlink(path.c_str());
        return false;
    }
    void* p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "[DDP] SHM disabled: mmap %s failed; using TCP\n", path.c_str());
        ::close(fd); ::unlink(path.c_str());
        return false;
    }
    std::memset(p, 0, total);
    auto* hdr = reinterpret_cast<ShmHeader*>(p);
    hdr->world_size = (uint32_t)cfg.world_size;
    hdr->generation = 0;
    hdr->nonce = nonce;
    __sync_synchronize();
    hdr->magic = kShmMagic;
    s.shm_fd   = fd;
    s.shm_base = p;
    s.shm_size = total;
    s.shm_path = path;
    s.shm_enabled = true;
    std::cout << "[DDP] SHM AllReduce enabled (" << path << ")"
              << (s.shm_use_futex ? " [futex]" : " [spin+yield]") << std::endl;
    return true;
}

// Attaches to the segment announced by rank 0 (worker). Throws on mismatch.
void shm_attach(PGState& s, const DDPConfig& cfg, uint64_t nonce) {
    std::string path = "/dev/shm/prometorch_ddp_" + std::to_string(cfg.master_port);
    size_t total = shm_total_size(cfg.world_size);
    int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0)
        throw std::runtime_error("DDP: rank " + std::to_string(cfg.rank) + " cannot open SHM segment " +
                                 path + " announced by rank 0: " + std::strerror(errno));
    struct stat st{};
    if (::fstat(fd, &st) != 0 || (size_t)st.st_size != total) {
        ::close(fd);
        throw std::runtime_error("DDP: SHM segment " + path + " has an unexpected size (world_size differs between ranks?)");
    }
    void* p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("DDP: mmap of SHM segment " + path + " failed");
    }
    auto* hdr = reinterpret_cast<ShmHeader*>(p);
    if (__atomic_load_n(&hdr->magic, __ATOMIC_ACQUIRE) != kShmMagic || hdr->nonce != nonce ||
        hdr->world_size != (uint32_t)cfg.world_size) {
        ::munmap(p, total); ::close(fd);
        throw std::runtime_error("DDP: SHM segment " + path + " does not belong to this job "
                                 "(stale segment or world_size mismatch)");
    }
    s.shm_fd   = fd;
    s.shm_base = p;
    s.shm_size = total;
    s.shm_enabled = true;
}

void init_hub(PGState& s, const DDPConfig& cfg, Clock::time_point deadline) {
    int listen_fd = (int)::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) throw std::runtime_error("DDP: socket() failed");
    set_reuseaddr(listen_fd);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)cfg.master_port);
    if (::inet_pton(AF_INET, cfg.master_addr.c_str(), &addr.sin_addr) <= 0) {
        // Fall back to INADDR_ANY for robustness on Elbrus.
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    }
    if (::bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        close_sock(listen_fd);
        throw std::runtime_error("DDP: bind() failed on " + cfg.master_addr +
                                 ":" + std::to_string(cfg.master_port));
    }
    if (::listen(listen_fd, std::max(16, 2 * cfg.world_size)) < 0) {
        close_sock(listen_fd);
        throw std::runtime_error("DDP: listen() failed");
    }
    set_nonblocking(listen_fd, true);

    // Connections that have not yet announced their rank. A client that never
    // speaks (port scanner, half-open peer) cannot block the rendezvous.
    struct Pending { int fd; unsigned char buf[4]; int got; };
    std::vector<Pending> pending;
    int identified = 0;
    auto fail = [&](const std::string& msg) {
        close_sock(listen_fd);
        for (auto& p : pending) if (p.fd >= 0) close_sock(p.fd);
        close_all_peers(s);
        throw std::runtime_error(msg);
    };

    while (identified < cfg.world_size - 1) {
        int wait_ms = std::min(ms_left(deadline), 200);
        if (wait_ms == 0) {
            std::string missing;
            for (int r = 1; r < cfg.world_size; ++r)
                if (s.peers[r] < 0) missing += (missing.empty() ? "" : ",") + std::to_string(r);
            fail("DDP: rank 0 timed out after " + std::to_string(cfg.timeout_sec) +
                 " s waiting for rank(s) " + missing + " to join on port " + std::to_string(cfg.master_port));
        }
        std::vector<pollfd> pfds;
        pfds.push_back({listen_fd, POLLIN, 0});
        for (auto& p : pending) pfds.push_back({p.fd, POLLIN, 0});
        int n = ::poll(pfds.data(), pfds.size(), wait_ms);
        if (n < 0) {
            if (errno == EINTR) continue;
            fail(std::string("DDP: poll() failed: ") + std::strerror(errno));
        }
        if (n == 0) continue;
        for (size_t i = 0; i < pending.size(); ++i) {
            Pending& p = pending[i];
            if (!(pfds[i + 1].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            ssize_t k = ::recv(p.fd, p.buf + p.got, (size_t)(4 - p.got), MSG_DONTWAIT);
            if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
            if (k <= 0) { close_sock(p.fd); p.fd = -1; continue; }   // left before announcing a rank
            p.got += (int)k;
            if (p.got < 4) continue;
            int wr = (p.buf[0] << 24) | (p.buf[1] << 16) | (p.buf[2] << 8) | p.buf[3];
            if (wr <= 0 || wr >= cfg.world_size) {
                fail("DDP: a process connected to port " + std::to_string(cfg.master_port) +
                     " announced rank " + std::to_string(wr) + " (valid: 1.." +
                     std::to_string(cfg.world_size - 1) + ") — world_size differs between ranks?");
            }
            if (s.peers[wr] >= 0) {
                fail("DDP: rank " + std::to_string(wr) + " joined twice — two processes were started "
                     "with the same rank");
            }
            set_nonblocking(p.fd, false);
            set_socket_timeout(p.fd, cfg.timeout_sec);
            enable_tcp_nodelay(p.fd);
            s.peers[wr] = p.fd;
            p.fd = -1;   // owned by peers[] now
            ++identified;
        }
        pending.erase(std::remove_if(pending.begin(), pending.end(),
                                     [](const Pending& p) { return p.fd < 0; }),
                      pending.end());
        if (pfds[0].revents & POLLIN) {
            while (true) {
                sockaddr_in peer{};
                socklen_t   plen = sizeof(peer);
                int fd = (int)::accept(listen_fd, (sockaddr*)&peer, &plen);
                if (fd < 0) break;   // EAGAIN: drained
                set_nonblocking(fd, true);
                pending.push_back(Pending{fd, {0, 0, 0, 0}, 0});
            }
        }
    }
    close_sock(listen_fd);
    for (auto& p : pending) close_sock(p.fd);   // strays

    // Optional shared-memory backend: created BEFORE the workers are
    // acknowledged, so they can never attach to a segment of an older job.
    uint64_t nonce = 0;
    const char* shm_env = std::getenv("PT_DDP_SHM");
    const char* futex_env = std::getenv("PT_DDP_FUTEX");
    s.shm_use_futex = futex_env && futex_env[0] == '1';
    if (shm_env && shm_env[0] == '1' && cfg.world_size > 1 && cfg.world_size <= 16) {
        nonce = fresh_nonce();
        if (!shm_create(s, cfg, nonce)) nonce = 0;
    }
    // ack: [1][flags: bit0 = SHM, bit1 = futex][nonce, 8 bytes big-endian]
    unsigned char ack[10];
    ack[0] = 1;
    ack[1] = (unsigned char)((s.shm_enabled ? 1 : 0) | (s.shm_use_futex ? 2 : 0));
    pack_u64_be(nonce, ack + 2);
    for (int r = 1; r < cfg.world_size; ++r) {
        if (!send_all(s.peers[r], ack, sizeof(ack))) {
            close_all_peers(s);
            throw std::runtime_error("DDP: failed to send ack to rank " + std::to_string(r));
        }
    }
}

void init_worker(PGState& s, const DDPConfig& cfg, Clock::time_point deadline) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)cfg.master_port);
    if (::inet_pton(AF_INET, cfg.master_addr.c_str(), &addr.sin_addr) <= 0) {
        throw std::runtime_error("DDP: bad master_addr " + cfg.master_addr);
    }
    int fd = -1, err = 0;
    while (true) {
        int left = ms_left(deadline);
        if (left == 0) break;
        fd = connect_with_timeout(addr, std::min(left, 2000), err);
        if (fd >= 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(100, std::max(1, ms_left(deadline)))));
    }
    if (fd < 0) {
        throw std::runtime_error("DDP: connect timeout to " + cfg.master_addr + ":" +
                                 std::to_string(cfg.master_port) + " (" + std::strerror(err) + ")");
    }
    set_socket_timeout(fd, cfg.timeout_sec);
    enable_tcp_nodelay(fd);

    unsigned char rb[4];
    rb[0] = (unsigned char)((cfg.rank >> 24) & 0xFF);
    rb[1] = (unsigned char)((cfg.rank >> 16) & 0xFF);
    rb[2] = (unsigned char)((cfg.rank >>  8) & 0xFF);
    rb[3] = (unsigned char)( cfg.rank        & 0xFF);
    if (!send_all(fd, rb, 4)) {
        close_sock(fd);
        throw std::runtime_error("DDP: failed to send rank");
    }
    unsigned char ack[10];
    if (!recv_all(fd, ack, sizeof(ack)) || ack[0] != 1) {
        close_sock(fd);
        throw std::runtime_error("DDP: no ack from rank 0 (rank 0 failed, timed out, or rejected rank " +
                                 std::to_string(cfg.rank) + ")");
    }
    s.peers[0] = fd;
    s.shm_use_futex = (ack[1] & 2) != 0;
    if (ack[1] & 1) {
        try {
            shm_attach(s, cfg, unpack_u64_be(ack + 2));
        } catch (...) {
            close_all_peers(s);
            throw;
        }
    }
}

}  // namespace
#endif  // !_WIN32

void init_process_group(const DDPConfig& cfg) {
    auto& s = pg();
    std::lock_guard<std::mutex> lk(s.mu);

    if (s.initialized) {
        throw std::runtime_error("init_process_group: already initialized");
    }
    if (cfg.world_size < 1 || cfg.rank < 0 || cfg.rank >= cfg.world_size) {
        throw std::runtime_error("init_process_group: bad rank/world_size");
    }
    if (cfg.timeout_sec <= 0) {
        throw std::runtime_error("init_process_group: timeout_sec must be > 0");
    }

    s.rank        = cfg.rank;
    s.world_size  = cfg.world_size;
    s.timeout_sec = cfg.timeout_sec;
    s.peers.assign(cfg.world_size, -1);
    s.shm_enabled = false;
    s.shm_use_futex = false;
    s.shm_gen = 0;
    s.shm_broken = false;

    if (cfg.world_size == 1) {
        s.initialized = true;
        return;
    }

#if !defined(_WIN32)
    const auto deadline = Clock::now() + std::chrono::seconds(cfg.timeout_sec);
    if (cfg.rank == 0) init_hub(s, cfg, deadline);
    else               init_worker(s, cfg, deadline);
#else
    if (cfg.rank == 0) {
        // ---- HUB: listen, accept N-1 workers ----
        int listen_fd = (int)::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) throw std::runtime_error("DDP: socket() failed");
        set_reuseaddr(listen_fd);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons((uint16_t)cfg.master_port);
        if (::inet_pton(AF_INET, cfg.master_addr.c_str(), &addr.sin_addr) <= 0) {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        }
        if (::bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
            close_sock(listen_fd);
            throw std::runtime_error("DDP: bind() failed on " + cfg.master_addr +
                                     ":" + std::to_string(cfg.master_port));
        }
        if (::listen(listen_fd, cfg.world_size) < 0) {
            close_sock(listen_fd);
            throw std::runtime_error("DDP: listen() failed");
        }
        for (int accepted = 0; accepted < cfg.world_size - 1; ++accepted) {
            sockaddr_in peer{};
            socklen_t   plen = sizeof(peer);
            int fd = (int)::accept(listen_fd, (sockaddr*)&peer, &plen);
            if (fd < 0) { close_sock(listen_fd); throw std::runtime_error("DDP: accept() failed"); }
            set_socket_timeout(fd, cfg.timeout_sec);
            unsigned char rb[4];
            if (!recv_all(fd, rb, 4)) {
                close_sock(fd); close_sock(listen_fd);
                throw std::runtime_error("DDP: failed to read worker rank");
            }
            int worker_rank = (rb[0]<<24) | (rb[1]<<16) | (rb[2]<<8) | rb[3];
            if (worker_rank <= 0 || worker_rank >= cfg.world_size || s.peers[worker_rank] >= 0) {
                close_sock(fd); close_sock(listen_fd);
                throw std::runtime_error("DDP: bogus or duplicate worker rank " + std::to_string(worker_rank));
            }
            enable_tcp_nodelay(fd);
            s.peers[worker_rank] = fd;
        }
        close_sock(listen_fd);
        unsigned char ack[10] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int r = 1; r < cfg.world_size; ++r) {
            if (!send_all(s.peers[r], ack, sizeof(ack))) {
                throw std::runtime_error("DDP: failed to send ack to rank " + std::to_string(r));
            }
        }
    } else {
        int fd = (int)::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) throw std::runtime_error("DDP: socket() failed");
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons((uint16_t)cfg.master_port);
        if (::inet_pton(AF_INET, cfg.master_addr.c_str(), &addr.sin_addr) <= 0) {
            close_sock(fd);
            throw std::runtime_error("DDP: bad master_addr " + cfg.master_addr);
        }
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(cfg.timeout_sec);
        bool connected = false;
        while (std::chrono::steady_clock::now() < deadline) {
            if (::connect(fd, (sockaddr*)&addr, sizeof(addr)) == 0) { connected = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!connected) {
            close_sock(fd);
            throw std::runtime_error("DDP: connect timeout to " + cfg.master_addr +
                                     ":" + std::to_string(cfg.master_port));
        }
        set_socket_timeout(fd, cfg.timeout_sec);
        enable_tcp_nodelay(fd);
        unsigned char rb[4];
        rb[0] = (unsigned char)((cfg.rank >> 24) & 0xFF);
        rb[1] = (unsigned char)((cfg.rank >> 16) & 0xFF);
        rb[2] = (unsigned char)((cfg.rank >>  8) & 0xFF);
        rb[3] = (unsigned char)( cfg.rank        & 0xFF);
        if (!send_all(fd, rb, 4)) { close_sock(fd); throw std::runtime_error("DDP: failed to send rank"); }
        unsigned char ack[10];
        if (!recv_all(fd, ack, sizeof(ack)) || ack[0] != 1) {
            close_sock(fd);
            throw std::runtime_error("DDP: no ack from rank 0");
        }
        s.peers[0] = fd;
    }
#endif
    s.initialized = true;
}

void destroy_process_group() {
    auto& s = pg();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.initialized) return;
    for (int fd : s.peers) {
        if (fd >= 0) close_sock(fd);
    }
#if !defined(_WIN32)
    if (s.shm_base) {
        ::munmap(s.shm_base, s.shm_size);
        s.shm_base = nullptr;
        s.shm_size = 0;
    }
    if (s.shm_fd >= 0) { ::close(s.shm_fd); s.shm_fd = -1; }
    if (!s.shm_path.empty() && s.rank == 0) {
        ::unlink(s.shm_path.c_str());
    }
    s.shm_path.clear();
    s.shm_enabled = false;
    s.shm_use_futex = false;
    s.shm_gen = 0;
    s.shm_broken = false;
    s.pending_gather.active = false;
    s.pending_gather.data = nullptr;
    s.pending_gather.per_rank_count = 0;
#endif
    s.peers.clear();
    s.io_buf.clear();
    s.initialized = false;
    s.rank = 0;
    s.world_size = 1;
}

bool is_initialized() { return pg().initialized; }
int  get_rank()       { return pg().rank; }
int  get_world_size() { return pg().world_size; }

// ============================================================================
// Collectives
// ============================================================================
#if !defined(_WIN32)

// ---- Futex-based barrier helpers (Option F Step 5) -------------------------
// These drop in to replace the bounded-spin + sched_yield pattern. sched_yield
// has 1 ms (one scheduler tick) wake latency on stock Linux; futex_wait is
// microseconds. Agent 9 measured 375 μs median waiter stall → multiplying
// 73 AR/token = 27 ms — that's the 95% straggler overhead we're chasing.

static inline void shm_futex_wait(uint32_t* addr, uint32_t expected) {
#ifdef SYS_futex
    // FUTEX_WAIT sleeps if *addr == expected; returns immediately (EAGAIN) if
    // *addr already advanced since caller observed it. Safe against races.
    // Note: NO FUTEX_PRIVATE_FLAG — our SHM region is shared across processes,
    // and private-futexes only match between threads in the same address
    // space; using it here caused a cross-process deadlock.
    // Bounded sleep (20 ms) so that deadlines, aborts and dead peers are
    // noticed even if a wake-up is missed.
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 20 * 1000 * 1000;
    ::syscall(SYS_futex, addr, FUTEX_WAIT,
              expected, &ts, nullptr, 0);
#else
    (void)addr; (void)expected;
    sched_yield();  // fallback if no futex syscall constant available
#endif
}

static inline void shm_futex_wake_all(uint32_t* addr) {
#ifdef SYS_futex
    ::syscall(SYS_futex, addr, FUTEX_WAKE,
              INT32_MAX, nullptr, nullptr, 0);
#else
    (void)addr;
#endif
}

static const char* shm_abort_reason(uint32_t code) {
    switch (code) {
        case kAbortMismatch: return "ranks called different collectives or passed different element counts";
        case kAbortTimeout:  return "a rank timed out waiting for its peers";
        case kAbortPeerDead: return "a rank lost the connection to a peer (peer process died)";
        default:             return "unknown error";
    }
}

// Marks the process group as failed (first failure wins), wakes every waiter
// on every rank, and throws on this rank.
[[noreturn]] static void shm_fail(PGState& s, uint32_t code, const std::string& msg) {
    auto* hdr = reinterpret_cast<ShmHeader*>(s.shm_base);
    uint32_t expected = kAbortNone;
    if (__atomic_compare_exchange_n(&hdr->abort_code, &expected, code, false,
                                    __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
        __atomic_store_n(&hdr->abort_rank, (uint32_t)s.rank, __ATOMIC_SEQ_CST);
    }
    shm_futex_wake_all(&hdr->generation);
    for (int i = 0; i < 16; ++i) {
        shm_futex_wake_all(reinterpret_cast<uint32_t*>(&hdr->arrived[i]));
        shm_futex_wake_all(reinterpret_cast<uint32_t*>(&hdr->departed[i]));
    }
    s.shm_broken = true;
    throw std::runtime_error(msg);
}

static void shm_check_abort(PGState& s) {
    auto* hdr = reinterpret_cast<ShmHeader*>(s.shm_base);
    uint32_t code = __atomic_load_n(&hdr->abort_code, __ATOMIC_ACQUIRE);
    if (code != kAbortNone) {
        s.shm_broken = true;
        throw std::runtime_error("DDP SHM: process group aborted by rank " +
                                 std::to_string(__atomic_load_n(&hdr->abort_rank, __ATOMIC_ACQUIRE)) +
                                 ": " + shm_abort_reason(code));
    }
}

// Returns the rank of a peer whose TCP connection was closed (process died),
// or -1. In SHM mode the sockets are idle, so EOF means the peer is gone.
static int shm_dead_peer(PGState& s) {
    std::vector<pollfd> pfds;
    std::vector<int> ranks;
    for (int r = 0; r < s.world_size; ++r) {
        if (r == s.rank || s.peers[r] < 0) continue;
        pfds.push_back({s.peers[r], POLLIN, 0});
        ranks.push_back(r);
    }
    if (pfds.empty()) return -1;
    if (::poll(pfds.data(), pfds.size(), 0) <= 0) return -1;
    for (size_t i = 0; i < pfds.size(); ++i) {
        if (pfds[i].revents & (POLLERR | POLLNVAL)) return ranks[i];
        if (pfds[i].revents & (POLLIN | POLLHUP)) {
            char c;
            ssize_t n = ::recv(pfds[i].fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
            if (n == 0) return ranks[i];   // orderly shutdown / process exit
            // n > 0: data of a later TCP collective already queued — peer alive
        }
    }
    return -1;
}

// Slow-path bookkeeping of one wait: deadline, abort flag, peer liveness.
struct ShmWaiter {
    PGState& s;
    const char* what;
    Clock::time_point deadline;
    Clock::time_point next_probe;
    ShmWaiter(PGState& st, const char* w)
        : s(st), what(w),
          deadline(Clock::now() + std::chrono::seconds(st.timeout_sec)),
          next_probe(Clock::now() + std::chrono::milliseconds(20)) {}
    void tick() {
        shm_check_abort(s);
        auto now = Clock::now();
        if (now >= next_probe) {
            next_probe = now + std::chrono::milliseconds(20);
            int dead = shm_dead_peer(s);
            if (dead >= 0)
                shm_fail(s, kAbortPeerDead, std::string("DDP SHM ") + what + ": rank " +
                         std::to_string(dead) + " closed its connection (process died)");
        }
        if (now >= deadline)
            shm_fail(s, kAbortTimeout, std::string("DDP SHM ") + what + ": timed out after " +
                     std::to_string(s.timeout_sec) + " s waiting for peers (stalled or dead rank; "
                     "DDPConfig::timeout_sec)");
    }
};

// Spin for ~1024 iters (cache-hot fast path when peers are microseconds away),
// then block until *counter >= threshold. Uses futex_wait when use_futex=true,
// otherwise sched_yield (legacy behaviour). The slow path is bounded.
static inline void shm_wait_counter_ge(std::atomic<uint32_t>* counter,
                                       uint32_t threshold, bool use_futex,
                                       PGState& s, const char* what) {
    for (int i = 0; i < 1024; ++i) {
        if (counter->load(std::memory_order_acquire) >= threshold) return;
        __sync_synchronize();
    }
    ShmWaiter w(s, what);
    while (true) {
        uint32_t cur = counter->load(std::memory_order_acquire);
        if (cur >= threshold) return;
        w.tick();
        if (use_futex) {
            shm_futex_wait(reinterpret_cast<uint32_t*>(counter), cur);
        } else {
            sched_yield();
        }
    }
}

// Spin/block until generation counter strictly exceeds `gen_val`.
// `gen_ptr` is a plain uint32_t (not atomic in the struct) but aligned writes
// are atomic on x86/E2K/ARM; use __atomic_load_n for fence semantics.
static inline void shm_wait_gen_advance(uint32_t* gen_ptr, uint32_t gen_val,
                                        bool use_futex, PGState& s, const char* what) {
    for (int i = 0; i < 1024; ++i) {
        if (__atomic_load_n(gen_ptr, __ATOMIC_ACQUIRE) > gen_val) return;
        __sync_synchronize();
    }
    ShmWaiter w(s, what);
    while (true) {
        uint32_t cur = __atomic_load_n(gen_ptr, __ATOMIC_ACQUIRE);
        if (cur > gen_val) return;
        w.tick();
        if (use_futex) {
            shm_futex_wait(gen_ptr, cur);
        } else {
            sched_yield();
        }
    }
}

// Every SHM collective starts here: refuse to run on a group that already failed.
static inline void shm_precheck(PGState& s) {
    if (s.shm_broken) throw std::runtime_error("DDP SHM: process group is unusable after an earlier failure");
    shm_check_abort(s);
}

// Shared-memory AllReduce. Called when s.shm_enabled. For small payloads
// (<1 MB) this skips kernel syscalls entirely and just reads/writes
// cache-coherent shared memory backed by /dev/shm.
//
// Protocol (per AllReduce):
//   1. Every rank r: memcpy own tensor → shm_rank_slot(r); post numel/kind.
//   2. Every rank r: atomic inc hdr->arrived[gen % 16]. Full store fence.
//   3. Workers (r>0): spin-wait until generation advances.
//      Rank 0: spin-wait until arrived[gen%16] == world_size, validate the
//      posted counts, then sum all rank slots into shm_sum_slot().
//      Sets hdr->generation++.
//   4. Workers see new generation → memcpy shm_sum_slot → output tensor.
//   5. Rank 0 waits for all workers to depart → resets arrived/departed.
//
// For our use case (up to 64K float = 256 KB per AllReduce) this is
// sub-100us on a 4-core box vs ~2-5ms for TCP loopback on Эльбрус.
static void all_reduce_shm(PGState& s, float* data, int64_t numel) {
    size_t nbytes = (size_t)numel * sizeof(float);
    if (nbytes > kShmSlotSize) {
        // Fallback to TCP for oversize tensors.
        throw std::runtime_error("all_reduce_shm: payload > 1MB, unset PT_DDP_SHM");
    }
    shm_precheck(s);

    char* base = static_cast<char*>(s.shm_base);
    auto* hdr  = reinterpret_cast<ShmHeader*>(base);
    uint32_t gen = s.shm_gen;
    const bool use_futex = s.shm_use_futex;

    // 1. Deposit own payload and describe it.
    float* my_slot = reinterpret_cast<float*>(shm_rank_slot(base, s.rank));
    std::memcpy(my_slot, data, nbytes);
    hdr->meta[s.rank].numel = (uint64_t)numel;
    hdr->meta[s.rank].kind  = kKindAllReduce;
    __sync_synchronize();  // writes visible before arrival signal

    // 2. Signal arrival. Last arriver wakes any peer futex-waiting on this
    // counter (rank 0, typically, which is blocked at step 3a).
    uint32_t new_arrived = hdr->arrived[gen % 16]
                              .fetch_add(1, std::memory_order_release) + 1;
    if (use_futex && new_arrived == (uint32_t)s.world_size) {
        shm_futex_wake_all(reinterpret_cast<uint32_t*>(&hdr->arrived[gen % 16]));
    }

    if (s.rank == 0) {
        // 3a. Wait for all ranks to deposit.
        shm_wait_counter_ge(&hdr->arrived[gen % 16],
                            (uint32_t)s.world_size, use_futex, s, "all_reduce");
        for (int r = 1; r < s.world_size; ++r) {
            if (hdr->meta[r].kind != kKindAllReduce || hdr->meta[r].numel != (uint64_t)numel) {
                shm_fail(s, kAbortMismatch,
                         "DDP SHM all_reduce: rank " + std::to_string(r) + " posted " +
                         (hdr->meta[r].kind == kKindAllReduce ? "all_reduce" : "a different collective") +
                         " of " + std::to_string(hdr->meta[r].numel) + " elements, rank 0 posted all_reduce of " +
                         std::to_string(numel) + " elements");
            }
        }
        // Reduce (sum) all rank slots -> sum slot. sum_slot == rank_slot(0),
        // so rank 0's deposit is already at sum. Accumulate workers 1..ws-1.
        float* sum = reinterpret_cast<float*>(shm_sum_slot(base));
        for (int r = 1; r < s.world_size; ++r) {
            const float* src = reinterpret_cast<const float*>(shm_rank_slot(base, r));
            for (int64_t i = 0; i < numel; ++i) sum[i] += src[i];
        }
        std::memcpy(data, sum, nbytes);
        __sync_synchronize();
        // 4. Publish new generation so workers see result is ready, and wake
        // every worker currently blocked at their "wait for gen advance".
        hdr->generation = gen + 1;
        __sync_synchronize();
        if (use_futex) {
            shm_futex_wake_all(&hdr->generation);
        }
        // Wait for all workers to depart (pick up sum) before reusing buffers.
        shm_wait_counter_ge(&hdr->departed[gen % 16],
                            (uint32_t)(s.world_size - 1), use_futex, s, "all_reduce");
        // Reset counters for next round.
        hdr->arrived[gen % 16].store(0, std::memory_order_release);
        hdr->departed[gen % 16].store(0, std::memory_order_release);
    } else {
        // Workers: wait for rank 0 to publish new generation.
        shm_wait_gen_advance(&hdr->generation, gen, use_futex, s, "all_reduce");
        // 4. Copy sum back to output tensor.
        const float* sum = reinterpret_cast<const float*>(shm_sum_slot(base));
        std::memcpy(data, sum, nbytes);
        // Signal departure. If we're the last worker to depart, wake rank 0
        // (which is futex-waiting on departed == world_size - 1).
        uint32_t new_departed = hdr->departed[gen % 16]
                                    .fetch_add(1, std::memory_order_release) + 1;
        if (use_futex && new_departed == (uint32_t)(s.world_size - 1)) {
            shm_futex_wake_all(reinterpret_cast<uint32_t*>(&hdr->departed[gen % 16]));
        }
    }

    s.shm_gen = gen + 1;
}
#endif  // !_WIN32

// Shared implementation — takes raw data+numel, dispatches to SHM or TCP.
static void all_reduce_impl(float* data, int64_t numel) {
    auto& s = pg();
    if (!s.initialized) {
        throw std::runtime_error("all_reduce: process group not initialized");
    }
    if (s.world_size == 1) return;
    if (numel == 0) return;
    if (numel < 0) throw std::runtime_error("all_reduce: negative element count");

    size_t nbytes = (size_t)numel * sizeof(float);

#if !defined(_WIN32)
    if (s.shm_enabled && nbytes <= kShmSlotSize) {
        all_reduce_shm(s, data, numel);
        return;
    }
#endif

    if (s.rank == 0) {
        // 1) recv from each worker, 2) sum into local, 3) broadcast result.
        if (s.io_buf.size() < nbytes) s.io_buf.resize(nbytes);
        float* tmp = reinterpret_cast<float*>(s.io_buf.data());

        for (int r = 1; r < s.world_size; ++r) {
            if (!recv_msg(s.peers[r], tmp, nbytes, "all_reduce", r)) {
                throw std::runtime_error("all_reduce: recv from rank " +
                                         std::to_string(r) + " failed");
            }
            for (int64_t i = 0; i < numel; ++i) data[i] += tmp[i];
        }
        for (int r = 1; r < s.world_size; ++r) {
            if (!send_msg(s.peers[r], data, nbytes)) {
                throw std::runtime_error("all_reduce: send to rank " +
                                         std::to_string(r) + " failed");
            }
        }
    } else {
        if (!send_msg(s.peers[0], data, nbytes)) {
            throw std::runtime_error("all_reduce: send to rank 0 failed");
        }
        if (!recv_msg(s.peers[0], data, nbytes, "all_reduce", 0)) {
            throw std::runtime_error("all_reduce: recv from rank 0 failed");
        }
    }
}

// The Tensor overloads operate on the raw float32 storage: anything else would
// silently reinterpret bytes (Float64/Half) or touch elements outside a view.
static void check_collective_tensor(const at::Tensor& t, const char* what) {
    if (t.dtype() != c10::ScalarType::Float) {
        throw std::runtime_error(std::string(what) + ": only float32 tensors are supported (got dtype " +
                                 c10::toString(t.dtype()) + ")");
    }
    if (!t.is_contiguous()) {
        throw std::runtime_error(std::string(what) + ": tensor must be contiguous "
                                 "(call .contiguous() and copy the result back)");
    }
}

// Tensor overload: delegates to the raw-pointer implementation.
void all_reduce(at::Tensor& tensor) {
    if (!tensor.defined() || tensor.numel() == 0) return;
    check_collective_tensor(tensor, "all_reduce");
    all_reduce_impl(tensor.mutable_data_ptr<float>(), tensor.numel());
}

// Raw-pointer overload — hot path for TP forward (per-layer collectives).
// Avoids the at::empty + 2 memcpys around each call.
void all_reduce_inplace(float* data, int64_t numel) {
    all_reduce_impl(data, numel);
}

// ============================================================================
// all_gather_inplace — SHM concat collective for Option F TP path.
//
// Semantics: on entry, rank r's slice [r * per_rank_count, (r+1) * per_rank_count)
// of `data` holds its contribution (other slots may be garbage). On return,
// every rank has the full concatenated vector of size world_size * per_rank_count.
//
// Wire protocol is similar to all_reduce_shm (generation counter + arrived[] +
// departed[]) but without the reducer step — every rank participates
// symmetrically in reading all other ranks' slots.
// ============================================================================
#if !defined(_WIN32)
// Split into post (deposit + arrival signal) and wait (barrier + copy +
// departure signal). Caller may run independent compute between the two to
// overlap with the arrival barrier's straggler wait.
static void all_gather_shm_post(PGState& s, float* data, int64_t per_rank_count) {
    size_t slice_bytes = (size_t)per_rank_count * sizeof(float);
    if (slice_bytes > kShmSlotSize) {
        throw std::runtime_error(
            "all_gather_shm_post: per-rank slice > kShmSlotSize (1MB).");
    }
    shm_precheck(s);

    char* base = static_cast<char*>(s.shm_base);
    auto* hdr  = reinterpret_cast<ShmHeader*>(base);
    uint32_t gen = s.shm_gen;
    const bool use_futex = s.shm_use_futex;

    // 1. Deposit own slice into own SHM slot and describe it.
    float* my_slot = reinterpret_cast<float*>(shm_rank_slot(base, s.rank));
    const float* my_slice = data + (int64_t)s.rank * per_rank_count;
    std::memcpy(my_slot, my_slice, slice_bytes);
    hdr->meta[s.rank].numel = (uint64_t)per_rank_count;
    hdr->meta[s.rank].kind  = kKindAllGather;
    __sync_synchronize();

    // 2. Signal arrival. Last arriver wakes any peer futex-waiting.
    uint32_t new_arrived = hdr->arrived[gen % 16]
                              .fetch_add(1, std::memory_order_release) + 1;
    if (use_futex && new_arrived == (uint32_t)s.world_size) {
        shm_futex_wake_all(reinterpret_cast<uint32_t*>(&hdr->arrived[gen % 16]));
    }

    // Stash state for the matching wait() call.
    s.pending_gather.data = data;
    s.pending_gather.per_rank_count = per_rank_count;
    s.pending_gather.gen = gen;
    s.pending_gather.active = true;
}

static void all_gather_shm_wait(PGState& s) {
    if (!s.pending_gather.active) return;
    s.pending_gather.active = false;   // a failure below must not leave a dangling post

    char* base = static_cast<char*>(s.shm_base);
    auto* hdr  = reinterpret_cast<ShmHeader*>(base);
    uint32_t gen = s.pending_gather.gen;
    int64_t per_rank_count = s.pending_gather.per_rank_count;
    float* data = s.pending_gather.data;
    size_t slice_bytes = (size_t)per_rank_count * sizeof(float);
    const bool use_futex = s.shm_use_futex;

    // 3. Wait for all ranks to deposit.
    shm_wait_counter_ge(&hdr->arrived[gen % 16],
                        (uint32_t)s.world_size, use_futex, s, "all_gather");
    for (int r = 0; r < s.world_size; ++r) {
        if (hdr->meta[r].kind != kKindAllGather || hdr->meta[r].numel != (uint64_t)per_rank_count) {
            shm_fail(s, kAbortMismatch,
                     "DDP SHM all_gather: rank " + std::to_string(r) + " posted " +
                     (hdr->meta[r].kind == kKindAllGather ? "all_gather" : "a different collective") +
                     " of " + std::to_string(hdr->meta[r].numel) + " elements per rank, rank " +
                     std::to_string(s.rank) + " posted all_gather of " + std::to_string(per_rank_count));
        }
    }

    // 4. Parallel gather: every rank copies all OTHER slots into its output.
    for (int r = 0; r < s.world_size; ++r) {
        if (r == s.rank) continue;
        const float* src = reinterpret_cast<const float*>(shm_rank_slot(base, r));
        float* dst = data + (int64_t)r * per_rank_count;
        std::memcpy(dst, src, slice_bytes);
    }

    // 5. Signal departure. Last departer wakes rank 0.
    uint32_t new_departed = hdr->departed[gen % 16]
                                .fetch_add(1, std::memory_order_release) + 1;
    if (use_futex && new_departed == (uint32_t)s.world_size) {
        shm_futex_wake_all(reinterpret_cast<uint32_t*>(&hdr->departed[gen % 16]));
    }

    if (s.rank == 0) {
        shm_wait_counter_ge(&hdr->departed[gen % 16],
                            (uint32_t)s.world_size, use_futex, s, "all_gather");
        hdr->arrived[gen % 16].store(0, std::memory_order_release);
        hdr->departed[gen % 16].store(0, std::memory_order_release);
        __sync_synchronize();
        hdr->generation = gen + 1;
        if (use_futex) shm_futex_wake_all(&hdr->generation);
    } else {
        shm_wait_gen_advance(&hdr->generation, gen, use_futex, s, "all_gather");
    }

    s.shm_gen = gen + 1;
    s.pending_gather.data = nullptr;
    s.pending_gather.per_rank_count = 0;
}

// Convenience wrapper: post + wait with no overlap.
static void all_gather_shm(PGState& s, float* data, int64_t per_rank_count) {
    all_gather_shm_post(s, data, per_rank_count);
    all_gather_shm_wait(s);
}
#endif

void all_gather_post(float* data, int64_t per_rank_count) {
    auto& s = pg();
    if (!s.initialized) {
        throw std::runtime_error("all_gather_post: process group not initialized");
    }
    if (s.world_size == 1 || per_rank_count == 0) return;

#if !defined(_WIN32)
    if (s.shm_enabled) {
        if (s.pending_gather.active) {
            throw std::runtime_error(
                "all_gather_post: a previous post is still pending");
        }
        all_gather_shm_post(s, data, per_rank_count);
        return;
    }
#endif
    // TCP fallback: no true async path — run the sync version now, and mark
    // nothing pending so wait() is a no-op. Keeps the split-API contract
    // on non-SHM hosts (correctness preserved, no overlap gain).
    all_gather_inplace(data, per_rank_count);
}

void all_gather_wait() {
    auto& s = pg();
    if (!s.initialized) return;
    if (s.world_size == 1) return;
#if !defined(_WIN32)
    if (s.shm_enabled && s.pending_gather.active) {
        all_gather_shm_wait(s);
        return;
    }
#endif
    // TCP fallback already ran the collective inside `post`; nothing to do.
}

void all_gather_inplace(float* data, int64_t per_rank_count) {
    auto& s = pg();
    if (!s.initialized) {
        throw std::runtime_error("all_gather_inplace: process group not initialized");
    }
    if (s.world_size == 1) return;
    if (per_rank_count == 0) return;

#if !defined(_WIN32)
    if (s.shm_enabled) {
        all_gather_shm(s, data, per_rank_count);
        return;
    }
#endif

    // TCP fallback: star-topology gather + broadcast through rank 0. Slow but
    // correct — keeps non-SHM hosts functional (debug / cross-host runs).
    int64_t numel = (int64_t)s.world_size * per_rank_count;
    size_t  slice_bytes = (size_t)per_rank_count * sizeof(float);
    size_t  full_bytes  = (size_t)numel * sizeof(float);

    if (s.rank == 0) {
        // Rank 0 already has its own slice in data[0..]. Receive each worker's
        // slice into its correct position.
        for (int r = 1; r < s.world_size; ++r) {
            float* dst = data + (int64_t)r * per_rank_count;
            if (!recv_msg(s.peers[r], dst, slice_bytes, "all_gather_inplace", r)) {
                throw std::runtime_error("all_gather_inplace: recv from rank " +
                                         std::to_string(r) + " failed");
            }
        }
        // Broadcast assembled full vector back to everyone.
        for (int r = 1; r < s.world_size; ++r) {
            if (!send_msg(s.peers[r], data, full_bytes)) {
                throw std::runtime_error("all_gather_inplace: send to rank " +
                                         std::to_string(r) + " failed");
            }
        }
    } else {
        float* my_slice = data + (int64_t)s.rank * per_rank_count;
        if (!send_msg(s.peers[0], my_slice, slice_bytes)) {
            throw std::runtime_error("all_gather_inplace: send to rank 0 failed");
        }
        if (!recv_msg(s.peers[0], data, full_bytes, "all_gather_inplace", 0)) {
            throw std::runtime_error("all_gather_inplace: recv from rank 0 failed");
        }
    }
}

void broadcast(at::Tensor& tensor, int src_rank) {
    auto& s = pg();
    if (!s.initialized) {
        throw std::runtime_error("broadcast: process group not initialized");
    }
    if (s.world_size == 1) return;
    if (!tensor.defined() || tensor.numel() == 0) return;
    if (src_rank < 0 || src_rank >= s.world_size) {
        throw std::runtime_error("broadcast: bad src_rank");
    }
    check_collective_tensor(tensor, "broadcast");

    int64_t numel = tensor.numel();
    size_t  nbytes = (size_t)numel * sizeof(float);
    float*  data   = tensor.mutable_data_ptr<float>();

    if (src_rank == 0) {
        if (s.rank == 0) {
            for (int r = 1; r < s.world_size; ++r) {
                if (!send_msg(s.peers[r], data, nbytes))
                    throw std::runtime_error("broadcast: send to " + std::to_string(r));
            }
        } else {
            if (!recv_msg(s.peers[0], data, nbytes, "broadcast", 0))
                throw std::runtime_error("broadcast: recv from rank 0");
        }
    } else {
        // Star topology: route through rank 0.
        if (s.rank == src_rank) {
            if (!send_msg(s.peers[0], data, nbytes))
                throw std::runtime_error("broadcast: src->0 failed");
        } else if (s.rank == 0) {
            if (s.io_buf.size() < nbytes) s.io_buf.resize(nbytes);
            if (!recv_msg(s.peers[src_rank], s.io_buf.data(), nbytes, "broadcast", src_rank))
                throw std::runtime_error("broadcast: 0<-src failed");
            std::memcpy(data, s.io_buf.data(), nbytes);
            for (int r = 1; r < s.world_size; ++r) {
                if (r == src_rank) continue;
                if (!send_msg(s.peers[r], data, nbytes))
                    throw std::runtime_error("broadcast: 0->r failed");
            }
        } else {
            if (!recv_msg(s.peers[0], data, nbytes, "broadcast", 0))
                throw std::runtime_error("broadcast: r<-0 failed");
        }
    }
}

void barrier() {
    auto& s = pg();
    if (!s.initialized) {
        throw std::runtime_error("barrier: process group not initialized");
    }
    if (s.world_size == 1) return;

    // Single-byte ping/pong: workers send 0xAA, rank 0 collects all then replies.
    unsigned char tok = 0xAA;
    if (s.rank == 0) {
        unsigned char rx;
        for (int r = 1; r < s.world_size; ++r) {
            if (!recv_all(s.peers[r], &rx, 1))
                throw std::runtime_error("barrier: recv from " + std::to_string(r));
        }
        for (int r = 1; r < s.world_size; ++r) {
            if (!send_all(s.peers[r], &tok, 1))
                throw std::runtime_error("barrier: send to " + std::to_string(r));
        }
    } else {
        if (!send_all(s.peers[0], &tok, 1))
            throw std::runtime_error("barrier: worker send");
        unsigned char rx;
        if (!recv_all(s.peers[0], &rx, 1))
            throw std::runtime_error("barrier: worker recv");
    }
}

// ============================================================================
// DistributedDataParallel wrapper
// ============================================================================
DistributedDataParallel::DistributedDataParallel(std::shared_ptr<nn::Module> module,
                                                 const DDPConfig& cfg,
                                                 bool broadcast_init_params)
    : nn::Module("DistributedDataParallel"),
      module_(std::move(module)),
      cfg_(cfg)
{
    if (!module_) throw std::runtime_error("DDP: module is null");
    register_module("module", module_);

    if (!is_initialized()) {
        throw std::runtime_error(
            "DDP: call torch::distributed::init_process_group(cfg) before "
            "constructing DistributedDataParallel");
    }

    if (broadcast_init_params && cfg_.world_size > 1) {
        // Identical starting weights: broadcast all parameters from rank 0.
        auto params = module_->parameters(/*recurse=*/true);
        for (auto* p : params) {
            if (!p) continue;
            at::Tensor& t = p->data();
            if (!t.defined() || t.numel() == 0) continue;
            broadcast(t, /*src_rank=*/0);
        }
        auto bufs = module_->buffers(/*recurse=*/true);
        for (auto* b : bufs) {
            if (!b) continue;
            at::Tensor& t = b->data();
            if (!t.defined() || t.numel() == 0) continue;
            broadcast(t, /*src_rank=*/0);
        }
    }
}

at::Tensor DistributedDataParallel::forward(const at::Tensor& input) {
    return module_->forward(input);
}
at::Tensor DistributedDataParallel::forward(const at::Tensor& a, const at::Tensor& b) {
    return module_->forward(a, b);
}
at::Tensor DistributedDataParallel::forward(const std::vector<at::Tensor>& inputs) {
    return module_->forward(inputs);
}

void DistributedDataParallel::allreduce_grads() {
    if (cfg_.world_size <= 1) return;
    // no_sync(): user is doing gradient accumulation across micro-batches.
    // Skip the AllReduce; .grad accumulates locally for the next forward.
    if (!require_grad_sync_) return;

    // Every rank must issue the SAME sequence of collectives. Which parameters
    // hold a gradient differs between ranks when a parameter is unused on some
    // of them (data-dependent branches); iterating "params that have a grad"
    // paired unrelated tensors across ranks. Protocol:
    //   1) unique trainable parameters in registration order (tied weights once);
    //   2) all-reduce a has-grad flag per parameter;
    //   3) parameters without a grad on any rank are skipped everywhere (their
    //      .grad stays undefined); the others are all-reduced on every rank, a
    //      rank without a local grad contributing zeros (PyTorch DDP
    //      find_unused_parameters semantics), then divided by world_size.
    auto params = module_->parameters(/*recurse=*/true);
    std::vector<at::Tensor> uniq;
    std::unordered_set<const void*> seen;
    for (auto* p : params) {
        if (!p) continue;
        at::Tensor& w = p->data();
        if (!w.defined() || !w.requires_grad()) continue;
        if (seen.insert(w.getIntrusivePtr().get()).second) uniq.push_back(w);
    }
    if (uniq.empty()) return;

    at::Tensor flags = at::zeros({(int64_t)uniq.size()});
    float* fl = flags.mutable_data_ptr<float>();
    for (size_t i = 0; i < uniq.size(); ++i) {
        auto* meta = uniq[i].autograd_meta();
        fl[i] = (meta && meta->grad_ && meta->grad_->numel() > 0) ? 1.0f : 0.0f;
    }
    all_reduce(flags);

    const float inv = 1.0f / (float)cfg_.world_size;
    for (size_t i = 0; i < uniq.size(); ++i) {
        if (fl[i] == 0.0f) continue;   // unused on every rank
        at::Tensor& w = uniq[i];
        auto* meta = w.autograd_meta();
        at::Tensor g;
        if (meta && meta->grad_) g = at::Tensor(meta->grad_);
        if (!g.defined() || g.numel() == 0) {
            g = at::zeros(w.sizes().vec());
            torch::autograd::ensure_autograd_meta_impl(w)->grad_ = g.getIntrusivePtr();
        }
        at::Tensor gc = g.is_contiguous() ? g : g.contiguous();
        all_reduce(gc);

        float*  gd = gc.mutable_data_ptr<float>();
        int64_t n  = gc.numel();
        for (int64_t k = 0; k < n; ++k) gd[k] *= inv;
        if (gc.getIntrusivePtr().get() != g.getIntrusivePtr().get()) g.copy_(gc);
    }
}

}  // namespace distributed
}  // namespace torch
