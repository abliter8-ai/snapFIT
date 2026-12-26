// SPDX-License-Identifier: Apache-2.0
// snapFIT Hybrid Phase 1: Multi-process Hexagon v73 NPU Coprocessor Client (IP-540/IP-549 npud ABI)
#include "snapfit_npu.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml_fitq2_arm_i8mm.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

enum {
    IP540_HELLO  = 1,
    IP540_WEIGHT = 2,
    IP540_COMMIT = 3,
    IP540_RUN    = 4,
    IP540_BYE    = 5,
    IP540_RUNID  = 6,
    IP540_IOBUF  = 7,
};

#define IP540_MAX_GROUP 16

struct ip540_msg {
    uint32_t op;
    int32_t  status;
    uint32_t a, b, c, d;
    uint64_t u, v;
    char     name[128];
    int32_t  ids[IP540_MAX_GROUP];
    uint64_t off[IP540_MAX_GROUP + 1];
    double   t[4];
};

static_assert(sizeof(ip540_msg) == 400, "ip540_msg wire layout mismatch");

struct NpuProc {
    int         idx        = -1;
    std::string sock_path;
    int         fd         = -1;
    std::string shm_name;
    uint8_t *   shm        = nullptr;
    size_t      shm_bytes  = 0;
    uint8_t *   iobuf      = nullptr;
    size_t      iobuf_bytes = 0;
    uint64_t    used_bytes = 0;
    int         n_weights  = 0;
    bool        committed  = false;
};

struct NpuWeight {
    int                 proc_idx      = -1;
    int                 wid           = -1;
    int                 N             = 0;
    int                 K             = 0;
    bool                can_cpu_split = false;
    Fitq2SnapMatrixView view{};
};

struct NpuExpertStack {
    int                  proc_idx = -1;
    int                  wid      = -1;
    int                  N        = 0;
    int                  K        = 0;
    int                  n_exp    = 0;
    int                  n_hot    = 0;
    std::vector<int16_t> eid_to_slot; // size n_exp, -1 = cold (CPU)
};

struct CandidateExpertStack {
    std::string          name;
    const ggml_tensor *  tensor     = nullptr;
    int                  layer      = -1;
    int                  order      = 0;
    bool                 is_down    = false;
    int                  N          = 0;
    int                  K          = 0;
    int                  n_exp      = 0;
    ggml_type            wt         = GGML_TYPE_Q4_K;
    std::vector<int>     hot_eids;
    size_t               qbytes     = 0;
};

struct HotIdPair {
    int32_t it;
    int32_t ie;
    int32_t slot;
};

struct ColdIdPair {
    int32_t it;
    int32_t ie;
    int32_t eid;
};

struct CandidateWeight {
    std::string           name;
    const ggml_tensor *   tensor       = nullptr;
    int                   layer        = -1;
    int                   order        = 0;
    bool                  is_ftq2      = false;
    bool                  reorder_24x3 = false;
    int                   N            = 0;
    int                   K            = 0;
    size_t                qbytes       = 0;
    Fitq2SnapMatrixView   view{};
};

struct GroupFollower {
    int    wid       = -1;
    int    N         = 0;
    int    M         = 0;
    size_t cache_off = 0; // float offset into g_npu.group_cache
    bool   completed = false;
};

struct LeaderPlan {
    int                              proc_idx = -1;
    int                              K        = 0;
    int                              M        = 0;
    std::vector<int>                 wids;
    std::vector<int>                 Ns;
    std::vector<const NpuWeight *>   weights;
    std::vector<const ggml_tensor *> follower_nodes;
};

struct FollowerLookup {
    size_t cache_off = 0;
    int    N         = 0;
    int    M         = 0;
    bool   completed = false;
};

struct NpuState {
    std::mutex                                           mu;
    std::atomic<bool>                                    ready{false};
    std::atomic<bool>                                    aborted{false};
    bool                                                 atexit_registered = false;
    int                                                  min_m = 16;
    int                                                  max_m = 1000000;
    int                                                  cpu_split_pct = 0;
    bool                                                 group_enabled = true;
    bool                                                 debug = false;
    int                                                  verify_limit = 0;
    std::vector<float>                                   verify_buf;
    ggml_type                                            weight_type = GGML_TYPE_Q4_K;
    std::string                                          cache_dir;
    std::vector<NpuProc>                                 procs;
    std::unordered_map<const void *, NpuWeight>          weight_map;
    std::unordered_map<const void *, NpuExpertStack>     exp_map;
    int                                                  min_exp_tok = 64;
    bool                                                 last_call_ok = true;
    // Shared scratch for MUL_MAT_ID hot/cold partition (written by ith==0 before barrier)
    std::vector<HotIdPair>                               id_hot_pairs;
    std::vector<ColdIdPair>                              id_cold_pairs;
    std::vector<int32_t>                                 id_cold_eids;
    std::vector<int32_t>                                 id_cold_off;
    std::vector<int32_t>                                 id_cold_cnt;
    std::vector<int32_t>                                 id_cold_idx;
    bool                                                 id_run_ok = true;
    // Per-graph plan populated single-threaded in snapfit_npu_begin_graph()
    std::unordered_map<const ggml_tensor *, LeaderPlan>     leader_map;
    std::unordered_map<const ggml_tensor *, FollowerLookup> follower_map;
    std::vector<float>                                      group_cache;
    // Concurrent CPU+NPU token-split worker & scratch
    std::mutex                                           rpc_mu;
    std::condition_variable                              rpc_cv_go;
    std::condition_variable                              rpc_cv_done;
    std::thread                                          rpc_thread;
    bool                                                 rpc_stop = false;
    bool                                                 rpc_has_job = false;
    bool                                                 rpc_busy = false;
    int                                                  rpc_fd = -1;
    ip540_msg                                            rpc_msg{};
    bool                                                 rpc_ok = false;
    double                                               rpc_dt_us = 0.0;
    ggml_fitq2::Fitq2A8Activations                       tail_a8;
    std::vector<float>                                   tail_y;
    // Cumulative session stats
    std::atomic<uint64_t>                                calls{0};
    std::atomic<uint64_t>                                grouped_ops{0};
    std::atomic<uint64_t>                                macs{0};
    std::atomic<uint64_t>                                wall_us{0};
    std::atomic<uint64_t>                                dsp_us{0};
    std::atomic<uint64_t>                                cpu_split_ops{0};
    std::atomic<uint64_t>                                cpu_split_toks{0};
    std::atomic<uint64_t>                                id_calls{0};
    std::atomic<uint64_t>                                id_pairs{0};
    std::atomic<uint64_t>                                id_wall_us{0};
    std::atomic<uint64_t>                                id_dsp_us{0};
};

NpuState g_npu;

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

int env_int(const char * key, int fallback) {
    const char * v = std::getenv(key);
    if (!v || !*v) return fallback;
    char * end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    return (end && end != v) ? static_cast<int>(parsed) : fallback;
}

std::vector<size_t> parse_csv_sizes(const char * env_val, size_t n_procs, size_t fallback) {
    std::vector<size_t> out;
    if (env_val && *env_val) {
        std::string s(env_val);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
            if (!tok.empty()) {
                char * end = nullptr;
                long v = std::strtol(tok.c_str(), &end, 10);
                if (end && end != tok.c_str() && v > 0) {
                    out.push_back(static_cast<size_t>(v));
                }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    if (out.empty()) out.push_back(fallback);
    while (out.size() < n_procs) {
        out.push_back(out.back());
    }
    return out;
}

uint64_t fnv1a_bytes(const void * data, size_t len, uint64_t seed) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string make_cache_path(const CandidateWeight & c, ggml_type wt) {
    if (g_npu.cache_dir.empty()) return {};
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(c.name.data(), c.name.size(), h);
    uint64_t meta[4] = {
        static_cast<uint64_t>(c.N),
        static_cast<uint64_t>(c.K),
        static_cast<uint64_t>(wt),
        static_cast<uint64_t>(ggml_nbytes(c.tensor))
    };
    h = fnv1a_bytes(meta, sizeof(meta), h);
    const size_t nbytes = ggml_nbytes(c.tensor);
    const size_t head = std::min<size_t>(64, nbytes);
    h = fnv1a_bytes(c.tensor->data, head, h);
    if (nbytes > 64) {
        const size_t tail = std::min<size_t>(64, nbytes - head);
        h = fnv1a_bytes(reinterpret_cast<const uint8_t *>(c.tensor->data) + nbytes - tail, tail, h);
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/%016llx.qblob",
                  g_npu.cache_dir.c_str(), static_cast<unsigned long long>(h));
    return std::string(buf);
}

bool try_read_cache(const std::string & path, uint8_t * dst, size_t expected_bytes) {
    if (path.empty()) return false;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) != expected_bytes) {
        ::close(fd);
        return false;
    }
    size_t done = 0;
    while (done < expected_bytes) {
        const ssize_t r = ::read(fd, dst + done, expected_bytes - done);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        done += static_cast<size_t>(r);
    }
    ::close(fd);
    return true;
}

void write_cache_atomic(const std::string & path, const uint8_t * src, size_t bytes) {
    if (path.empty()) return;
    char tmp[560];
    std::snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path.c_str(), static_cast<int>(::getpid()));
    const int fd = ::open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    size_t done = 0;
    bool ok = true;
    while (done < bytes) {
        const ssize_t w = ::write(fd, src + done, bytes - done);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            ok = false;
            break;
        }
        done += static_cast<size_t>(w);
    }
    ::close(fd);
    if (ok) {
        ::rename(tmp, path.c_str());
    } else {
        ::unlink(tmp);
    }
}

bool rpc(int fd, ip540_msg * m) {
    if (::send(fd, m, sizeof(*m), MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof(*m))) {
        return false;
    }
    if (::recv(fd, m, sizeof(*m), 0) != static_cast<ssize_t>(sizeof(*m))) {
        return false;
    }
    return m->status >= 0;
}

bool rpc_iobuf(int fd, ip540_msg * m, int * out_fd) {
    *out_fd = -1;
    if (::send(fd, m, sizeof(*m), MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof(*m))) {
        return false;
    }
    struct iovec iov = { m, sizeof(*m) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct msghdr mh;
    std::memset(&mh, 0, sizeof(mh));
    mh.msg_iov        = &iov;
    mh.msg_iovlen     = 1;
    mh.msg_control    = cbuf;
    mh.msg_controllen = sizeof(cbuf);
    if (::recvmsg(fd, &mh, 0) != static_cast<ssize_t>(sizeof(*m))) {
        return false;
    }
    struct cmsghdr * cm = CMSG_FIRSTHDR(&mh);
    if (cm && cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
        std::memcpy(out_fd, CMSG_DATA(cm), sizeof(int));
    }
    return m->status >= 0 && *out_fd >= 0;
}

bool is_ftq2_tensor(const ggml_tensor * w) {
    if (!w || !w->data || ggml_nbytes(w) < 64) return false;
    const uint32_t * hdr = reinterpret_cast<const uint32_t *>(w->data);
    return hdr[0] == 0x32515446u && hdr[1] == 0x00010002u;
}

int parse_blk_layer(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    const size_t dot2 = name.find('.', 4);
    if (dot2 == std::string::npos || dot2 == 4) return -1;
    int layer = 0;
    for (size_t i = 4; i < dot2; ++i) {
        if (name[i] < '0' || name[i] > '9') return -1;
        layer = layer * 10 + (name[i] - '0');
    }
    return layer;
}

bool is_eligible_dense_name(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return false;
    if (name.find("_exps.") != std::string::npos) return false;
    if (name.find(".weight") == std::string::npos) return false;
    return true;
}

void close_proc_locked(NpuProc & p) {
    if (p.fd >= 0) {
        ip540_msg m;
        std::memset(&m, 0, sizeof(m));
        m.op = IP540_BYE;
        ::send(p.fd, &m, sizeof(m), MSG_NOSIGNAL);
        ip540_msg reply;
        std::memset(&reply, 0, sizeof(reply));
        struct timeval tv { 1, 0 };
        ::setsockopt(p.fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::recv(p.fd, &reply, sizeof(reply), 0);
        ::close(p.fd);
        p.fd = -1;
    }
    if (p.iobuf && p.iobuf != MAP_FAILED) {
        ::munmap(p.iobuf, p.iobuf_bytes);
        p.iobuf = nullptr;
        p.iobuf_bytes = 0;
    }
    if (p.shm && p.shm != MAP_FAILED) {
        ::munmap(p.shm, p.shm_bytes);
        p.shm = nullptr;
        p.shm_bytes = 0;
    }
    if (!p.shm_name.empty()) {
        ::shm_unlink(p.shm_name.c_str());
        p.shm_name.clear();
    }
}

void start_rpc_worker_locked() {
    if (g_npu.rpc_thread.joinable()) return;
    g_npu.rpc_stop = false;
    g_npu.rpc_has_job = false;
    g_npu.rpc_busy = false;
    g_npu.rpc_thread = std::thread([]() {
        std::unique_lock<std::mutex> lk(g_npu.rpc_mu);
        for (;;) {
            g_npu.rpc_cv_go.wait(lk, []() { return g_npu.rpc_stop || g_npu.rpc_has_job; });
            if (g_npu.rpc_stop) break;
            const int fd = g_npu.rpc_fd;
            ip540_msg m = g_npu.rpc_msg;
            g_npu.rpc_has_job = false;
            lk.unlock();

            const double t0 = now_us();
            const bool ok = rpc(fd, &m);
            const double dt = now_us() - t0;

            lk.lock();
            g_npu.rpc_msg = m;
            g_npu.rpc_ok = ok;
            g_npu.rpc_dt_us = dt;
            g_npu.rpc_busy = false;
            g_npu.rpc_cv_done.notify_one();
        }
    });
}

void stop_rpc_worker_locked() {
    if (!g_npu.rpc_thread.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(g_npu.rpc_mu);
        g_npu.rpc_stop = true;
        g_npu.rpc_cv_go.notify_one();
    }
    g_npu.rpc_thread.join();
    g_npu.rpc_stop = false;
    g_npu.rpc_has_job = false;
    g_npu.rpc_busy = false;
}

void kick_async_rpc(int fd, const ip540_msg & m) {
    std::lock_guard<std::mutex> lk(g_npu.rpc_mu);
    g_npu.rpc_fd = fd;
    g_npu.rpc_msg = m;
    g_npu.rpc_ok = false;
    g_npu.rpc_dt_us = 0.0;
    g_npu.rpc_busy = true;
    g_npu.rpc_has_job = true;
    g_npu.rpc_cv_go.notify_one();
}

void wait_async_rpc(ip540_msg & out_m, bool & out_ok, double & out_dt_us) {
    std::unique_lock<std::mutex> lk(g_npu.rpc_mu);
    g_npu.rpc_cv_done.wait(lk, []() { return !g_npu.rpc_busy; });
    out_m = g_npu.rpc_msg;
    out_ok = g_npu.rpc_ok;
    out_dt_us = g_npu.rpc_dt_us;
}

void shutdown_locked() {
    g_npu.ready.store(false, std::memory_order_release);
    stop_rpc_worker_locked();
    if (g_npu.calls.load(std::memory_order_relaxed) > 0) {
        const uint64_t calls = g_npu.calls.load(std::memory_order_relaxed);
        const uint64_t gops  = g_npu.grouped_ops.load(std::memory_order_relaxed);
        const uint64_t macs  = g_npu.macs.load(std::memory_order_relaxed);
        const uint64_t csops = g_npu.cpu_split_ops.load(std::memory_order_relaxed);
        const uint64_t cstok = g_npu.cpu_split_toks.load(std::memory_order_relaxed);
        const double wall_ms = g_npu.wall_us.load(std::memory_order_relaxed) / 1000.0;
        const double dsp_ms  = g_npu.dsp_us.load(std::memory_order_relaxed) / 1000.0;
        const double tflops  = wall_ms > 0.0 ? (2.0 * macs / 1e12) / (wall_ms / 1000.0) : 0.0;
        const uint64_t id_c  = g_npu.id_calls.load(std::memory_order_relaxed);
        const uint64_t id_p  = g_npu.id_pairs.load(std::memory_order_relaxed);
        const double id_w_ms = g_npu.id_wall_us.load(std::memory_order_relaxed) / 1000.0;
        const double id_d_ms = g_npu.id_dsp_us.load(std::memory_order_relaxed) / 1000.0;
        std::fprintf(stderr,
            "[snapfit-npu] summary: rpcs=%llu products=%llu wall=%.1f ms dsp=%.1f ms eff=%.2f TFLOP/s cpu_split=%llu(%llu tok) id_rpcs=%llu(pairs=%llu wall=%.1f ms dsp=%.1f ms)\n",
            static_cast<unsigned long long>(calls),
            static_cast<unsigned long long>(gops),
            wall_ms, dsp_ms, tflops,
            static_cast<unsigned long long>(csops),
            static_cast<unsigned long long>(cstok),
            static_cast<unsigned long long>(id_c),
            static_cast<unsigned long long>(id_p),
            id_w_ms, id_d_ms);
    } else if (g_npu.id_calls.load(std::memory_order_relaxed) > 0) {
        std::fprintf(stderr,
            "[snapfit-npu] summary: id_rpcs=%llu pairs=%llu wall=%.1f ms dsp=%.1f ms\n",
            static_cast<unsigned long long>(g_npu.id_calls.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_npu.id_pairs.load(std::memory_order_relaxed)),
            g_npu.id_wall_us.load(std::memory_order_relaxed) / 1000.0,
            g_npu.id_dsp_us.load(std::memory_order_relaxed) / 1000.0);
    }
    for (auto & p : g_npu.procs) {
        close_proc_locked(p);
    }
    g_npu.procs.clear();
    g_npu.weight_map.clear();
    g_npu.exp_map.clear();
    g_npu.leader_map.clear();
    g_npu.follower_map.clear();
    g_npu.group_cache.clear();
    g_npu.calls.store(0, std::memory_order_relaxed);
    g_npu.grouped_ops.store(0, std::memory_order_relaxed);
    g_npu.macs.store(0, std::memory_order_relaxed);
    g_npu.wall_us.store(0, std::memory_order_relaxed);
    g_npu.dsp_us.store(0, std::memory_order_relaxed);
    g_npu.cpu_split_ops.store(0, std::memory_order_relaxed);
    g_npu.cpu_split_toks.store(0, std::memory_order_relaxed);
    g_npu.id_calls.store(0, std::memory_order_relaxed);
    g_npu.id_pairs.store(0, std::memory_order_relaxed);
    g_npu.id_wall_us.store(0, std::memory_order_relaxed);
    g_npu.id_dsp_us.store(0, std::memory_order_relaxed);
    g_npu.aborted.store(false, std::memory_order_relaxed);
}

bool stage_ftq2_weight_parallel(
    const CandidateWeight & c,
    ggml_type dst_type,
    uint8_t * dst_shm,
    int n_threads) {

    const size_t blob_bytes = ggml_nbytes(c.tensor);
    const size_t dst_rs     = ggml_row_size(dst_type, c.K);
    const int n_groups      = c.N / 128;
    const int workers       = std::max(1, std::min(n_threads, n_groups));
    const int block         = c.reorder_24x3 ? (c.N / 72) : 0;

    std::atomic<bool> ok{true};
    std::atomic<int>  next_g{0};

    auto worker = [&]() {
        std::vector<float> grp_f32(static_cast<size_t>(128) * static_cast<size_t>(c.K));
        while (ok.load(std::memory_order_relaxed)) {
            const int g = next_g.fetch_add(1, std::memory_order_relaxed);
            if (g >= n_groups) break;
            if (!ggml_fitq2_dequant_group128_f32(c.tensor->data, blob_bytes, g, grp_f32.data())) {
                ok.store(false, std::memory_order_relaxed);
                break;
            }
            const int r_base = g * 128;
            for (int r_in_g = 0; r_in_g < 128; ++r_in_g) {
                const int r_src = r_base + r_in_g;
                int r_out = r_src;
                if (c.reorder_24x3) {
                    const int c_in  = r_src / block;
                    const int c_out = (c_in % 3) * 24 + (c_in / 3);
                    r_out = c_out * block + (r_src % block);
                }
                const float * src_row = grp_f32.data() + static_cast<size_t>(r_in_g) * static_cast<size_t>(c.K);
                uint8_t * dst_row     = dst_shm + static_cast<size_t>(r_out) * dst_rs;
                ggml_quantize_chunk(dst_type, src_row, dst_row, 0, 1, c.K, nullptr);
            }
        }
    };

    if (workers == 1) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (int t = 0; t < workers; ++t) {
            threads.emplace_back(worker);
        }
        for (auto & th : threads) {
            th.join();
        }
    }
    return ok.load(std::memory_order_relaxed);
}

std::string make_exp_cache_path(const CandidateExpertStack & c) {
    if (g_npu.cache_dir.empty()) return {};
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(c.name.data(), c.name.size(), h);
    uint64_t meta[5] = {
        static_cast<uint64_t>(c.N),
        static_cast<uint64_t>(c.K),
        static_cast<uint64_t>(c.wt),
        static_cast<uint64_t>(c.hot_eids.size()),
        static_cast<uint64_t>(ggml_nbytes(c.tensor))
    };
    h = fnv1a_bytes(meta, sizeof(meta), h);
    h = fnv1a_bytes(c.hot_eids.data(), c.hot_eids.size() * sizeof(int), h);
    const size_t nbytes = ggml_nbytes(c.tensor);
    const size_t head = std::min<size_t>(128, nbytes);
    h = fnv1a_bytes(c.tensor->data, head, h);
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/exp_%016llx.qblob",
                  g_npu.cache_dir.c_str(), static_cast<unsigned long long>(h));
    return std::string(buf);
}

bool stage_ftqg_expert_stack_parallel(
    const CandidateExpertStack & c,
    uint8_t * dst_shm,
    int n_threads) {

    const uint8_t * base = static_cast<const uint8_t *>(c.tensor->data);
    const size_t wbytes = ggml_nbytes(c.tensor);
    const uint32_t * offs = reinterpret_cast<const uint32_t *>(base + 12);
    const size_t dst_rs = ggml_row_size(c.wt, c.K);
    const size_t exp_bytes = static_cast<size_t>(c.N) * dst_rs;
    const int n_hot = static_cast<int>(c.hot_eids.size());
    const int n_groups = c.N / 128;
    const int workers = std::max(1, std::min(n_threads, n_hot));

    std::atomic<int> next_s{0};
    std::atomic<bool> ok{true};
    auto worker = [&]() {
        std::vector<float> grp_f32(128u * static_cast<size_t>(c.K));
        for (;;) {
            const int s = next_s.fetch_add(1, std::memory_order_relaxed);
            if (s >= n_hot || !ok.load(std::memory_order_relaxed)) break;
            const int eid = c.hot_eids[static_cast<size_t>(s)];
            if (eid < 0 || eid >= c.n_exp || offs[eid + 1] <= offs[eid] || offs[eid + 1] > wbytes) {
                ok.store(false, std::memory_order_relaxed);
                break;
            }
            const uint8_t * slab = base + offs[eid];
            const size_t sbytes = offs[eid + 1] - offs[eid];
            uint8_t * exp_dst = dst_shm + static_cast<size_t>(s) * exp_bytes;
            for (int g = 0; g < n_groups; ++g) {
                if (!ggml_fitq2_dequant_group128_f32(slab, sbytes, g, grp_f32.data())) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
                for (int r_in_g = 0; r_in_g < 128; ++r_in_g) {
                    const int r_out = g * 128 + r_in_g;
                    const float * src_row = grp_f32.data() + static_cast<size_t>(r_in_g) * static_cast<size_t>(c.K);
                    uint8_t * dst_row = exp_dst + static_cast<size_t>(r_out) * dst_rs;
                    ggml_quantize_chunk(c.wt, src_row, dst_row, 0, 1, c.K, nullptr);
                }
            }
        }
    };
    if (workers == 1) {
        worker();
    } else {
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(workers));
        for (int t = 0; t < workers; ++t) ts.emplace_back(worker);
        for (auto & th : ts) th.join();
    }
    return ok.load(std::memory_order_relaxed);
}

bool stage_native_weight_parallel(
    const CandidateWeight & c,
    ggml_type dst_type,
    uint8_t * dst_shm,
    int n_threads) {

    const ggml_tensor * w = c.tensor;
    const size_t src_rs = w->nb[1];
    const size_t dst_rs = ggml_row_size(dst_type, c.K);

    if (w->type == dst_type && w->nb[0] == ggml_type_size(w->type)) {
        const uint8_t * src_bytes = reinterpret_cast<const uint8_t *>(w->data);
        for (int r = 0; r < c.N; ++r) {
            std::memcpy(dst_shm + static_cast<size_t>(r) * dst_rs,
                        src_bytes + static_cast<size_t>(r) * src_rs,
                        dst_rs);
        }
        return true;
    }

    const auto * traits = ggml_get_type_traits(w->type);
    if (!traits || !traits->to_float) {
        return false;
    }

    const int chunk_rows = 64;
    const int n_chunks   = (c.N + chunk_rows - 1) / chunk_rows;
    const int workers    = std::max(1, std::min(n_threads, n_chunks));
    std::atomic<int> next_chunk{0};

    auto worker = [&]() {
        std::vector<float> row_f32(static_cast<size_t>(c.K));
        for (;;) {
            const int ch = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (ch >= n_chunks) break;
            const int r0 = ch * chunk_rows;
            const int r1 = std::min(c.N, r0 + chunk_rows);
            for (int r = r0; r < r1; ++r) {
                const uint8_t * src_row = reinterpret_cast<const uint8_t *>(w->data) + static_cast<size_t>(r) * src_rs;
                traits->to_float(src_row, row_f32.data(), c.K);
                uint8_t * dst_row = dst_shm + static_cast<size_t>(r) * dst_rs;
                ggml_quantize_chunk(dst_type, row_f32.data(), dst_row, 0, 1, c.K, nullptr);
            }
        }
    };

    if (workers == 1) {
        worker();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (int t = 0; t < workers; ++t) {
            threads.emplace_back(worker);
        }
        for (auto & th : threads) {
            th.join();
        }
    }
    return true;
}

const NpuWeight * check_eligible_mul_mat(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_MUL_MAT) return nullptr;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (!w || !x || !w->data || !x->data || !dst->data) return nullptr;
    if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) return nullptr;
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return nullptr;
    if (x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return nullptr;
    if ((x->nb[1] % sizeof(float)) != 0 || (dst->nb[1] % sizeof(float)) != 0) return nullptr;

    const int M = static_cast<int>(x->ne[1]);
    if (M < g_npu.min_m || M > g_npu.max_m) return nullptr;

    const auto it = g_npu.weight_map.find(w->data);
    if (it == g_npu.weight_map.end()) return nullptr;

    const NpuWeight & nw = it->second;
    const int K = static_cast<int>(x->ne[0]);
    const int N = static_cast<int>(dst->ne[0]);
    if (K != nw.K || N != nw.N || dst->ne[1] != M) return nullptr;

    const NpuProc & proc = g_npu.procs[static_cast<size_t>(nw.proc_idx)];
    if (!proc.committed || proc.fd < 0 || !proc.iobuf) return nullptr;
    return &nw;
}

bool ranges_overlap(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

bool op_may_mutate_tensor(const ggml_tensor * node, const ggml_tensor * target) {
    if (!node || !target || !node->data || !target->data) return false;
    if (node->op == GGML_OP_NONE ||
        node->op == GGML_OP_VIEW ||
        node->op == GGML_OP_RESHAPE ||
        node->op == GGML_OP_PERMUTE ||
        node->op == GGML_OP_TRANSPOSE) {
        return false;
    }
    return ranges_overlap(node->data, ggml_nbytes(node), target->data, ggml_nbytes(target));
}

} // namespace

extern "C" bool snapfit_npu_init_model(
    const char * const * names,
    struct ggml_tensor * const * tensors,
    size_t count) {

    const char * env_socks = std::getenv("SNAPFIT_NPU");
    if (!env_socks || !*env_socks || !names || !tensors || count == 0) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_npu.mu);
    if (g_npu.ready.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "[snapfit-npu] target already active; skipping secondary/draft model\n");
        return false;
    }
    shutdown_locked();

    if (!g_npu.atexit_registered) {
        std::atexit(snapfit_npu_shutdown);
        g_npu.atexit_registered = true;
    }

    g_npu.min_m         = std::max(1, env_int("SNAPFIT_NPU_MIN_M", 16));
    g_npu.max_m         = std::max(g_npu.min_m, env_int("SNAPFIT_NPU_MAX_M", 1000000));
    g_npu.cpu_split_pct = std::max(0, std::min(45, env_int("SNAPFIT_NPU_CPU_SPLIT", 0)));
    g_npu.min_exp_tok   = std::max(1, env_int("SNAPFIT_NPU_EXPS_MIN_TOK", 64));
    g_npu.group_enabled = env_int("SNAPFIT_NPU_GROUP", 1) != 0;
    g_npu.debug         = env_int("SNAPFIT_NPU_DEBUG", 0) != 0;
    g_npu.verify_limit  = env_int("SNAPFIT_NPU_VERIFY", 0);

    if (const char * cdir = std::getenv("SNAPFIT_NPU_CACHE_DIR"); cdir && *cdir) {
        g_npu.cache_dir = cdir;
        ::mkdir(cdir, 0755);
    } else {
        g_npu.cache_dir.clear();
    }

    g_npu.weight_type = GGML_TYPE_Q4_K;
    if (const char * wt = std::getenv("SNAPFIT_NPU_WEIGHT_TYPE"); wt && *wt) {
        if (std::strcmp(wt, "q8_0") == 0) {
            g_npu.weight_type = GGML_TYPE_Q8_0;
        } else if (std::strcmp(wt, "q4_0") == 0) {
            g_npu.weight_type = GGML_TYPE_Q4_0;
        } else if (std::strcmp(wt, "q4_k") != 0) {
            std::fprintf(stderr, "[snapfit-npu] unknown SNAPFIT_NPU_WEIGHT_TYPE=%s, using q4_k\n", wt);
        }
    }

    const size_t io_mb   = static_cast<size_t>(std::max(16, env_int("SNAPFIT_NPU_IO_MB", 128)));
    const size_t shm_sz  = static_cast<size_t>(std::max(64, env_int("SNAPFIT_NPU_SHM_MB", 128))) << 20;
    const int n_workers  = std::max(1, env_int("SNAPFIT_NPU_STAGE_THREADS", 8));
    const int min_dim_n  = std::max(64, env_int("SNAPFIT_NPU_MIN_N", 512));
    const int min_dim_k  = std::max(256, env_int("SNAPFIT_NPU_MIN_K", 512));

    std::vector<std::string> sock_paths;
    {
        std::string s(env_socks);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
            if (!item.empty()) {
                sock_paths.push_back(std::move(item));
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    if (sock_paths.empty()) return false;

    const std::vector<size_t> max_mbs = parse_csv_sizes(
        std::getenv("SNAPFIT_NPU_MAX_MB"), sock_paths.size(), 900);

    const double t0 = now_us();

    for (size_t i = 0; i < sock_paths.size(); ++i) {
        NpuProc proc;
        proc.idx = static_cast<int>(i);
        proc.sock_path = sock_paths[i];
        proc.fd = ::socket(AF_UNIX, SOCK_SEQPACKET, 0);
        if (proc.fd < 0) {
            std::fprintf(stderr, "[snapfit-npu] socket() failed for %s: %s\n",
                         proc.sock_path.c_str(), std::strerror(errno));
            continue;
        }
        struct sockaddr_un ad;
        std::memset(&ad, 0, sizeof(ad));
        ad.sun_family = AF_UNIX;
        if (proc.sock_path.size() >= sizeof(ad.sun_path)) {
            ::close(proc.fd);
            continue;
        }
        std::strncpy(ad.sun_path, proc.sock_path.c_str(), sizeof(ad.sun_path) - 1);
        if (::connect(proc.fd, reinterpret_cast<struct sockaddr *>(&ad), sizeof(ad)) != 0) {
            std::fprintf(stderr, "[snapfit-npu] connect(%s) failed: %s\n",
                         proc.sock_path.c_str(), std::strerror(errno));
            ::close(proc.fd);
            continue;
        }

        char sname[64];
        std::snprintf(sname, sizeof(sname), "/snapfit-npu-%d-%zu", static_cast<int>(::getpid()), i);
        proc.shm_name = sname;
        const int sfd = ::shm_open(sname, O_CREAT | O_RDWR | O_EXCL, 0600);
        if (sfd < 0) {
            ::shm_unlink(sname);
            std::fprintf(stderr, "[snapfit-npu] shm_open(%s) failed: %s\n", sname, std::strerror(errno));
            ::close(proc.fd);
            continue;
        }
        if (::ftruncate(sfd, static_cast<off_t>(shm_sz)) != 0) {
            ::close(sfd);
            ::shm_unlink(sname);
            ::close(proc.fd);
            continue;
        }
        void * mapped = ::mmap(nullptr, shm_sz, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
        ::close(sfd);
        if (mapped == MAP_FAILED) {
            ::shm_unlink(sname);
            ::close(proc.fd);
            continue;
        }
        proc.shm = reinterpret_cast<uint8_t *>(mapped);
        proc.shm_bytes = shm_sz;

        ip540_msg m;
        std::memset(&m, 0, sizeof(m));
        m.op = IP540_HELLO;
        m.u  = shm_sz;
        m.a  = 1024;
        std::strncpy(m.name, sname, sizeof(m.name) - 1);
        const bool hello_ok = rpc(proc.fd, &m);
        ::shm_unlink(sname);
        proc.shm_name.clear();
        if (!hello_ok) {
            std::fprintf(stderr, "[snapfit-npu] IP540_HELLO failed on %s (status=%d)\n",
                         proc.sock_path.c_str(), m.status);
            close_proc_locked(proc);
            continue;
        }

        std::memset(&m, 0, sizeof(m));
        m.op = IP540_IOBUF;
        m.a  = static_cast<uint32_t>(io_mb);
        int iofd = -1;
        if (!rpc_iobuf(proc.fd, &m, &iofd)) {
            std::fprintf(stderr, "[snapfit-npu] IP540_IOBUF (%zu MB) failed on %s (status=%d)\n",
                         io_mb, proc.sock_path.c_str(), m.status);
            if (iofd >= 0) ::close(iofd);
            close_proc_locked(proc);
            continue;
        }
        void * iomap = ::mmap(nullptr, m.u, PROT_READ | PROT_WRITE, MAP_SHARED, iofd, 0);
        ::close(iofd);
        if (iomap == MAP_FAILED) {
            std::fprintf(stderr, "[snapfit-npu] mmap(iobuf) failed on %s\n", proc.sock_path.c_str());
            close_proc_locked(proc);
            continue;
        }
        proc.iobuf = reinterpret_cast<uint8_t *>(iomap);
        proc.iobuf_bytes = static_cast<size_t>(m.u);
        g_npu.procs.push_back(std::move(proc));
    }

    if (g_npu.procs.empty()) {
        std::fprintf(stderr, "[snapfit-npu] warning: no npud sockets connected; staying on CPU\n");
        return false;
    }

    std::vector<CandidateWeight> candidates;
    std::unordered_map<const void *, bool> seen_ptrs;
    for (size_t i = 0; i < count; ++i) {
        const char * cname = names[i];
        const ggml_tensor * w = tensors[i];
        if (!cname || !w || !w->data) continue;
        std::string sname(cname);
        if (!is_eligible_dense_name(sname)) continue;
        const int layer = parse_blk_layer(sname);
        if (layer < 0) continue;
        if (w->ne[2] != 1 || w->ne[3] != 1) continue;
        if (!seen_ptrs.emplace(w->data, true).second) continue;

        CandidateWeight cand;
        cand.name   = std::move(sname);
        cand.tensor = w;
        cand.layer  = layer;
        cand.order  = static_cast<int>(i);

        if (is_ftq2_tensor(w)) {
            Fitq2SnapMatrixView view{};
            if (!fitq2_snap_validate_matrix_slab(w->data, ggml_nbytes(w), &view)) continue;
            if ((view.rows_n % 128) != 0) continue;
            cand.is_ftq2      = true;
            cand.reorder_24x3 = (view.flags & FITQ2_FLAG_REORDER_DELTANET_24x3) != 0;
            cand.N            = view.rows_n;
            cand.K            = view.cols_k;
            cand.view         = view;
            if (cand.reorder_24x3 && (cand.N % 72) != 0) continue;
        } else {
            const auto * traits = ggml_get_type_traits(w->type);
            if (!traits) continue;
            if (w->type != g_npu.weight_type && !traits->to_float) continue;
            cand.is_ftq2 = false;
            cand.K       = static_cast<int>(w->ne[0]);
            cand.N       = static_cast<int>(w->ne[1]);
        }

        if (cand.K < min_dim_k || cand.N < min_dim_n) continue;
        if ((cand.K % 256) != 0 || (cand.N % 64) != 0) continue;

        cand.qbytes = static_cast<size_t>(cand.N) * ggml_row_size(g_npu.weight_type, cand.K);
        if (cand.qbytes > shm_sz) continue;
        candidates.push_back(std::move(cand));
    }

    std::sort(candidates.begin(), candidates.end(), [](const CandidateWeight & a, const CandidateWeight & b) {
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.order < b.order;
    });

    // Partition by whole layers across P npud procs using HTP expansion (1.15x + 64 KiB)
    std::map<int, std::vector<size_t>> by_layer;
    std::map<int, size_t> layer_htp_bytes;
    size_t total_htp_bytes = 0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const size_t htp_b = (candidates[i].qbytes * 115ULL) / 100ULL + 65536ULL;
        by_layer[candidates[i].layer].push_back(i);
        layer_htp_bytes[candidates[i].layer] += htp_b;
        total_htp_bytes += htp_b;
    }

    const size_t n_procs = g_npu.procs.size();
    std::vector<size_t> cap_bytes(n_procs, 0);
    size_t total_budget = 0;
    for (size_t p = 0; p < n_procs; ++p) {
        const size_t mb = max_mbs[static_cast<size_t>(g_npu.procs[p].idx)];
        cap_bytes[p] = (mb > 16 ? mb - 16 : mb) << 20;
        total_budget += cap_bytes[p];
    }

    // Proportional fill targets when total fits under total_budget so procs balance cleanly
    std::vector<size_t> target_bytes(n_procs, 0);
    if (total_htp_bytes <= total_budget && total_budget > 0) {
        for (size_t p = 0; p < n_procs; ++p) {
            const double frac = static_cast<double>(cap_bytes[p]) / static_cast<double>(total_budget);
            target_bytes[p] = std::min<size_t>(cap_bytes[p], static_cast<size_t>(total_htp_bytes * frac) + (32ULL << 20));
        }
    } else {
        target_bytes = cap_bytes;
    }

    std::vector<int> proc_assign(candidates.size(), -1);
    std::vector<size_t> planned_bytes(n_procs, 0);
    size_t cur_proc = 0;
    for (const auto & kv : by_layer) {
        const size_t lbytes = layer_htp_bytes[kv.first];
        while (cur_proc + 1 < n_procs &&
               planned_bytes[cur_proc] > 0 &&
               (planned_bytes[cur_proc] + lbytes > target_bytes[cur_proc] ||
                planned_bytes[cur_proc] + lbytes > cap_bytes[cur_proc])) {
            ++cur_proc;
        }
        if (planned_bytes[cur_proc] + lbytes > cap_bytes[cur_proc]) {
            // Try any remaining proc that can hold this layer before stopping
            bool placed = false;
            for (size_t alt = cur_proc + 1; alt < n_procs; ++alt) {
                if (planned_bytes[alt] + lbytes <= cap_bytes[alt]) {
                    cur_proc = alt;
                    placed = true;
                    break;
                }
            }
            if (!placed) break;
        }
        for (size_t idx : kv.second) {
            proc_assign[idx] = static_cast<int>(cur_proc);
        }
        planned_bytes[cur_proc] += lbytes;
    }

    size_t cache_hits = 0;
    std::vector<bool> proc_full(n_procs, false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        const int pidx = proc_assign[i];
        if (pidx < 0 || proc_full[static_cast<size_t>(pidx)]) continue;
        NpuProc & proc = g_npu.procs[static_cast<size_t>(pidx)];
        const CandidateWeight & c = candidates[i];

        const std::string cpath = make_cache_path(c, g_npu.weight_type);
        bool staged = try_read_cache(cpath, proc.shm, c.qbytes);
        if (staged) {
            ++cache_hits;
        } else {
            staged = c.is_ftq2
                ? stage_ftq2_weight_parallel(c, g_npu.weight_type, proc.shm, n_workers)
                : stage_native_weight_parallel(c, g_npu.weight_type, proc.shm, n_workers);
            if (staged && !cpath.empty()) {
                write_cache_atomic(cpath, proc.shm, c.qbytes);
            }
        }
        if (!staged) {
            if (g_npu.debug) {
                std::fprintf(stderr, "[snapfit-npu] skip staging %s\n", c.name.c_str());
            }
            continue;
        }

        ip540_msg m;
        std::memset(&m, 0, sizeof(m));
        m.op = IP540_WEIGHT;
        m.a  = static_cast<uint32_t>(g_npu.weight_type);
        m.b  = static_cast<uint32_t>(c.N);
        m.c  = static_cast<uint32_t>(c.K);
        m.d  = 1;
        m.u  = static_cast<uint64_t>(c.qbytes);
        m.v  = 0;
        std::strncpy(m.name, c.name.c_str(), sizeof(m.name) - 1);
        if (!rpc(proc.fd, &m)) {
            std::fprintf(stderr, "[snapfit-npu] IP540_WEIGHT stopped at %s on proc %d (st=%d)\n",
                         c.name.c_str(), pidx, m.status);
            proc_full[static_cast<size_t>(pidx)] = true;
            continue;
        }

        NpuWeight nw{};
        nw.proc_idx      = pidx;
        nw.wid           = m.status;
        nw.N             = c.N;
        nw.K             = c.K;
        nw.can_cpu_split = c.is_ftq2 && !c.reorder_24x3;
        nw.view          = c.view;
        g_npu.weight_map.emplace(c.tensor->data, nw);
        proc.used_bytes += c.qbytes;
        proc.n_weights += 1;
    }

    // Optional Step 3C: FTQG MoE routed expert stacks via IP540_RUNID (SNAPFIT_NPU_EXPS=1)
    const bool enable_exps = env_int("SNAPFIT_NPU_EXPS", 0) != 0;
    const int exp_max_k = std::max(2, env_int("SNAPFIT_NPU_EXPS_MAX_K", 128));
    const bool exp_skip_down = env_int("SNAPFIT_NPU_EXPS_SKIP_DOWN", 1) != 0;
    size_t exp_candidates_count = 0;
    if (enable_exps) {
        std::map<int, std::vector<int>> hot_rank_by_layer;
        if (const char * hf = std::getenv("SNAPFIT_NPU_EXPS_FILE"); hf && *hf) {
            if (FILE * f = std::fopen(hf, "r")) {
                char line[4096];
                while (std::fgets(line, sizeof(line), f)) {
                    char * p = line;
                    char * end = nullptr;
                    long layer = std::strtol(p, &end, 10);
                    if (!end || end == p) continue;
                    p = end;
                    std::vector<int> eids;
                    while (*p) {
                        long eid = std::strtol(p, &end, 10);
                        if (!end || end == p) break;
                        eids.push_back(static_cast<int>(eid));
                        p = end;
                    }
                    if (!eids.empty()) hot_rank_by_layer[static_cast<int>(layer)] = std::move(eids);
                }
                std::fclose(f);
            }
        }

        std::vector<CandidateExpertStack> ecands;
        for (size_t i = 0; i < count; ++i) {
            const char * cname = names[i];
            const ggml_tensor * w = tensors[i];
            if (!cname || !w || !w->data) continue;
            std::string sname(cname);
            if (sname.rfind("blk.", 0) != 0 || sname.find("_exps.weight") == std::string::npos) continue;
            const bool is_down = (sname.find("down_exps") != std::string::npos);
            if (is_down && exp_skip_down) continue;
            const int layer = parse_blk_layer(sname);
            if (layer < 0) continue;
            const size_t wb = ggml_nbytes(w);
            if (wb < 4096 || *reinterpret_cast<const uint32_t *>(w->data) != 0x47515446u) continue;
            const uint8_t * base = static_cast<const uint8_t *>(w->data);
            const uint32_t ver = *reinterpret_cast<const uint32_t *>(base + 4);
            const uint32_t n_exp = *reinterpret_cast<const uint32_t *>(base + 8);
            const uint32_t * offs = reinterpret_cast<const uint32_t *>(base + 12);
            if (ver != 1 || n_exp < 2 || 16 + static_cast<size_t>(n_exp + 1) * 4 > 4096 ||
                offs[0] != 4096 || offs[n_exp] > wb) {
                continue;
            }
            Fitq2SnapMatrixView v0{};
            if (!fitq2_snap_validate_matrix_slab(base + offs[0], offs[1] - offs[0], &v0)) continue;
            if ((v0.rows_n % 128) != 0 || (v0.cols_k % 32) != 0) continue;
            const ggml_type wt = ((v0.cols_k % 256) == 0) ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0;
            const size_t one_exp_bytes = static_cast<size_t>(v0.rows_n) * ggml_row_size(wt, v0.cols_k);
            int n_hot = std::min<int>(static_cast<int>(n_exp), exp_max_k);
            const size_t max_stack = std::min<size_t>(shm_sz, 232ULL << 20);
            if (one_exp_bytes > 0 && static_cast<size_t>(n_hot) * one_exp_bytes > max_stack) {
                n_hot = static_cast<int>(max_stack / one_exp_bytes);
            }
            if (n_hot < 2) continue;

            CandidateExpertStack ec;
            ec.name = std::move(sname);
            ec.tensor = w;
            ec.layer = layer;
            ec.order = static_cast<int>(i);
            ec.is_down = is_down;
            ec.N = v0.rows_n;
            ec.K = v0.cols_k;
            ec.n_exp = static_cast<int>(n_exp);
            ec.wt = wt;
            const auto rit = hot_rank_by_layer.find(layer);
            if (rit != hot_rank_by_layer.end() && !rit->second.empty()) {
                for (int eid : rit->second) {
                    if (eid >= 0 && eid < ec.n_exp && static_cast<int>(ec.hot_eids.size()) < n_hot) {
                        ec.hot_eids.push_back(eid);
                    }
                }
            }
            if (static_cast<int>(ec.hot_eids.size()) < 2) {
                ec.hot_eids.clear();
                ec.hot_eids.reserve(static_cast<size_t>(n_hot));
                for (int e = 0; e < n_hot; ++e) ec.hot_eids.push_back(e);
            }
            ec.qbytes = ec.hot_eids.size() * one_exp_bytes;
            ecands.push_back(std::move(ec));
        }

        std::sort(ecands.begin(), ecands.end(), [](const CandidateExpertStack & a, const CandidateExpertStack & b) {
            if (a.is_down != b.is_down) return !a.is_down;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.order < b.order;
        });
        exp_candidates_count = ecands.size();

        for (const auto & ec : ecands) {
            const size_t htp_b = (ec.qbytes * 115ULL) / 100ULL + 65536ULL;
            int chosen_p = -1;
            for (size_t p = 0; p < n_procs; ++p) {
                if (!proc_full[p] && planned_bytes[p] + htp_b <= cap_bytes[p]) {
                    chosen_p = static_cast<int>(p);
                    break;
                }
            }
            if (chosen_p < 0) continue;
            NpuProc & proc = g_npu.procs[static_cast<size_t>(chosen_p)];
            const std::string cpath = make_exp_cache_path(ec);
            bool staged = try_read_cache(cpath, proc.shm, ec.qbytes);
            if (staged) {
                ++cache_hits;
            } else {
                staged = stage_ftqg_expert_stack_parallel(ec, proc.shm, n_workers);
                if (staged && !cpath.empty()) {
                    write_cache_atomic(cpath, proc.shm, ec.qbytes);
                }
            }
            if (!staged) continue;

            ip540_msg m;
            std::memset(&m, 0, sizeof(m));
            m.op = IP540_WEIGHT;
            m.a  = static_cast<uint32_t>(ec.wt);
            m.b  = static_cast<uint32_t>(ec.N);
            m.c  = static_cast<uint32_t>(ec.K);
            m.d  = static_cast<uint32_t>(ec.hot_eids.size());
            m.u  = static_cast<uint64_t>(ec.qbytes);
            m.v  = static_cast<uint64_t>(ec.wt);
            std::strncpy(m.name, ec.name.c_str(), sizeof(m.name) - 1);
            if (!rpc(proc.fd, &m)) {
                std::fprintf(stderr, "[snapfit-npu] exp IP540_WEIGHT stopped at %s on proc %d (st=%d)\n",
                             ec.name.c_str(), chosen_p, m.status);
                proc_full[static_cast<size_t>(chosen_p)] = true;
                continue;
            }
            NpuExpertStack es;
            es.proc_idx = chosen_p;
            es.wid      = m.status;
            es.N        = ec.N;
            es.K        = ec.K;
            es.n_exp    = ec.n_exp;
            es.n_hot    = static_cast<int>(ec.hot_eids.size());
            es.eid_to_slot.assign(static_cast<size_t>(ec.n_exp), -1);
            for (int s = 0; s < es.n_hot; ++s) {
                es.eid_to_slot[static_cast<size_t>(ec.hot_eids[static_cast<size_t>(s)])] = static_cast<int16_t>(s);
            }
            g_npu.exp_map.emplace(ec.tensor->data, std::move(es));
            proc.used_bytes += ec.qbytes;
            proc.n_weights += 1;
            planned_bytes[static_cast<size_t>(chosen_p)] += htp_b;
        }
    }

    int committed_procs = 0;
    size_t committed_weights = 0;
    size_t committed_bytes = 0;
    for (auto & proc : g_npu.procs) {
        if (proc.n_weights == 0) {
            close_proc_locked(proc);
            continue;
        }
        ip540_msg m;
        std::memset(&m, 0, sizeof(m));
        m.op = IP540_COMMIT;
        if (!rpc(proc.fd, &m)) {
            std::fprintf(stderr, "[snapfit-npu] IP540_COMMIT failed on proc %d (st=%d)\n",
                         proc.idx, m.status);
            close_proc_locked(proc);
            continue;
        }
        const int32_t * okv = reinterpret_cast<const int32_t *>(proc.shm);
        int refused = 0;
        for (auto it = g_npu.weight_map.begin(); it != g_npu.weight_map.end();) {
            if (it->second.proc_idx == proc.idx) {
                const int wid = it->second.wid;
                if (wid < 0 || wid >= proc.n_weights || okv[wid] == 0) {
                    it = g_npu.weight_map.erase(it);
                    ++refused;
                    continue;
                }
            }
            ++it;
        }
        for (auto it = g_npu.exp_map.begin(); it != g_npu.exp_map.end();) {
            if (it->second.proc_idx == proc.idx) {
                const int wid = it->second.wid;
                if (wid < 0 || wid >= proc.n_weights || okv[wid] == 0) {
                    it = g_npu.exp_map.erase(it);
                    ++refused;
                    continue;
                }
            }
            ++it;
        }
        if (m.a == 0) {
            close_proc_locked(proc);
            continue;
        }
        if (refused > 0) {
            std::fprintf(stderr, "[snapfit-npu] proc %d: %d weights refused at commit (stay on CPU)\n",
                         proc.idx, refused);
        }
        proc.committed = true;
        ++committed_procs;
        committed_weights += m.a;
        committed_bytes   += static_cast<size_t>(m.u);
    }

    for (auto it = g_npu.weight_map.begin(); it != g_npu.weight_map.end();) {
        if (!g_npu.procs[static_cast<size_t>(it->second.proc_idx)].committed) {
            it = g_npu.weight_map.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_npu.exp_map.begin(); it != g_npu.exp_map.end();) {
        if (!g_npu.procs[static_cast<size_t>(it->second.proc_idx)].committed) {
            it = g_npu.exp_map.erase(it);
        } else {
            ++it;
        }
    }

    if (committed_procs == 0 || (g_npu.weight_map.empty() && g_npu.exp_map.empty())) {
        shutdown_locked();
        return false;
    }

    if (g_npu.cpu_split_pct > 0) {
        start_rpc_worker_locked();
    }

    const double elapsed_s = (now_us() - t0) / 1e6;
    std::fprintf(stderr,
        "[snapfit-npu] ready: %zu/%zu dense + %zu/%zu exp_stacks (%.1f MiB HTP %s, %d procs, min_M=%d, group=%d, cpu_split=%d%%, IO=%zu MiB, cache_hit=%zu) in %.2f s\n",
        g_npu.weight_map.size(),
        candidates.size(),
        g_npu.exp_map.size(),
        exp_candidates_count,
        committed_bytes / 1048576.0,
        ggml_type_name(g_npu.weight_type),
        committed_procs,
        g_npu.min_m,
        g_npu.group_enabled ? 1 : 0,
        g_npu.cpu_split_pct,
        io_mb,
        cache_hits,
        elapsed_s);

    g_npu.aborted.store(false, std::memory_order_relaxed);
    g_npu.ready.store(true, std::memory_order_release);
    return true;
}

extern "C" void snapfit_npu_begin_graph(const struct ggml_cgraph * cgraph) {
    g_npu.leader_map.clear();
    g_npu.follower_map.clear();
    if (!g_npu.ready.load(std::memory_order_acquire) ||
        g_npu.aborted.load(std::memory_order_relaxed) ||
        !g_npu.group_enabled ||
        !cgraph || !cgraph->nodes || cgraph->n_nodes <= 1) {
        return;
    }

    const int n_nodes = cgraph->n_nodes;
    std::unordered_set<const ggml_tensor *> assigned;
    size_t total_follower_floats = 0;

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * lead = cgraph->nodes[i];
        if (!lead || assigned.count(lead)) continue;
        const NpuWeight * nw_lead = check_eligible_mul_mat(lead);
        if (!nw_lead) continue;

        const ggml_tensor * shared_x = lead->src[1];
        const int M = static_cast<int>(shared_x->ne[1]);
        const int K = nw_lead->K;
        const size_t iobuf_lim = g_npu.procs[static_cast<size_t>(nw_lead->proc_idx)].iobuf_bytes;

        LeaderPlan plan;
        plan.proc_idx = nw_lead->proc_idx;
        plan.K        = K;
        plan.M        = M;
        plan.wids.push_back(nw_lead->wid);
        plan.Ns.push_back(nw_lead->N);
        plan.weights.push_back(nw_lead);

        size_t sum_yb = ((static_cast<size_t>(M) * static_cast<size_t>(nw_lead->N) * sizeof(float)) + 4095ull) & ~4095ull;
        const size_t xb = ((static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float)) + 4095ull) & ~4095ull;

        const int look_end = std::min(n_nodes, i + 16);
        for (int j = i + 1; j < look_end; ++j) {
            const ggml_tensor * cur = cgraph->nodes[j];
            if (!cur) continue;
            if (op_may_mutate_tensor(cur, shared_x)) break;
            if (assigned.count(cur)) continue;
            const NpuWeight * nw_cur = check_eligible_mul_mat(cur);
            if (!nw_cur) continue;
            if (nw_cur->proc_idx != plan.proc_idx || nw_cur->K != K || cur->src[1] != shared_x) continue;

            const size_t yb_j = ((static_cast<size_t>(M) * static_cast<size_t>(nw_cur->N) * sizeof(float)) + 4095ull) & ~4095ull;
            if (plan.wids.size() >= 4) break;
            // Ensure single-chunk or chunked execution fits comfortably inside iobuf (>=1 row)
            if (M <= 16 && xb + sum_yb + yb_j > iobuf_lim) break;

            plan.wids.push_back(nw_cur->wid);
            plan.Ns.push_back(nw_cur->N);
            plan.weights.push_back(nw_cur);
            plan.follower_nodes.push_back(cur);
            sum_yb += yb_j;
            if (xb + sum_yb > iobuf_lim && plan.follower_nodes.size() > 1) {
                // Keep smaller group if multi-product pushes beyond single-pass IO buffer
                // (Wait: for >= 2 chunks, single RPCs or chunked multi-product both work; limit single-chunk fit if needed)
            }
        }

        if (!plan.follower_nodes.empty()) {
            assigned.insert(lead);
            for (size_t fi = 0; fi < plan.follower_nodes.size(); ++fi) {
                const ggml_tensor * fnode = plan.follower_nodes[fi];
                const int fn = plan.Ns[fi + 1];
                assigned.insert(fnode);
                FollowerLookup fl;
                fl.cache_off = total_follower_floats;
                fl.N         = fn;
                fl.M         = M;
                fl.completed = false;
                g_npu.follower_map.emplace(fnode, fl);
                total_follower_floats += static_cast<size_t>(M) * static_cast<size_t>(fn);
            }
            g_npu.leader_map.emplace(lead, std::move(plan));
        }
    }

    if (total_follower_floats > g_npu.group_cache.size()) {
        g_npu.group_cache.resize(total_follower_floats);
    }
}

extern "C" bool snapfit_npu_try_mul_mat(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst) {

    if (!g_npu.ready.load(std::memory_order_acquire) ||
        g_npu.aborted.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!params || !dst || dst->op != GGML_OP_MUL_MAT) return false;

    // Fast path 1: check if this node was already computed as part of a leader's grouped IP540_RUN
    if (g_npu.group_enabled && !g_npu.follower_map.empty()) {
        const auto fit = g_npu.follower_map.find(dst);
        if (fit != g_npu.follower_map.end()) {
            const FollowerLookup & fl = fit->second;
            if (!fl.completed) return false;
            const int M = fl.M;
            const int N = fl.N;
            const size_t y_stride = dst->nb[1] / sizeof(float);
            float * dst_ptr = reinterpret_cast<float *>(dst->data);
            const float * cached = g_npu.group_cache.data() + fl.cache_off;
            const int r0 = (params->ith * M) / params->nth;
            const int r1 = ((params->ith + 1) * M) / params->nth;
            if (y_stride == static_cast<size_t>(N)) {
                if (r0 < r1) {
                    std::memcpy(dst_ptr + static_cast<size_t>(r0) * static_cast<size_t>(N),
                                cached + static_cast<size_t>(r0) * static_cast<size_t>(N),
                                static_cast<size_t>(r1 - r0) * static_cast<size_t>(N) * sizeof(float));
                }
            } else {
                for (int r = r0; r < r1; ++r) {
                    std::memcpy(dst_ptr + static_cast<size_t>(r) * y_stride,
                                cached + static_cast<size_t>(r) * static_cast<size_t>(N),
                                static_cast<size_t>(N) * sizeof(float));
                }
            }
            return true;
        }
    }

    const NpuWeight * nw_ptr = check_eligible_mul_mat(dst);
    if (!nw_ptr) return false;
    const NpuWeight & nw = *nw_ptr;

    const ggml_tensor * x = dst->src[1];
    const int M = static_cast<int>(x->ne[1]);
    const int K = nw.K;
    const int N0 = nw.N;
    NpuProc & proc = g_npu.procs[static_cast<size_t>(nw.proc_idx)];

    // Check if this node leads a grouped IP540_RUN
    const LeaderPlan * lplan = nullptr;
    if (g_npu.group_enabled && !g_npu.leader_map.empty()) {
        const auto lit = g_npu.leader_map.find(dst);
        if (lit != g_npu.leader_map.end()) {
            lplan = &lit->second;
        }
    }

    const int np = lplan ? static_cast<int>(lplan->wids.size()) : 1;
    const int * wid_arr = lplan ? lplan->wids.data() : &nw.wid;
    const int * n_arr   = lplan ? lplan->Ns.data()   : &N0;
    const NpuWeight * single_w = &nw;
    const NpuWeight * const * w_arr = lplan ? lplan->weights.data() : &single_w;

    // Concurrent CPU+NPU token split: Hexagon NPU processes [0, M_npu) while all 8 Oryon CPU cores
    // simultaneously compute [M_npu, M) via USMMLA + snapfit_repack for p = 0..np-1.
    int M_cpu = 0;
    int M_npu = M;
    if (g_npu.cpu_split_pct > 0 && M >= std::max(64, g_npu.min_m * 2) && g_npu.rpc_thread.joinable()) {
        bool all_split_ok = true;
        for (int p = 0; p < np; ++p) {
            if (!w_arr[p] || !w_arr[p]->can_cpu_split) {
                all_split_ok = false;
                break;
            }
        }
        if (all_split_ok) {
            int cand_cpu = ((M * g_npu.cpu_split_pct) / 100) & ~3;
            if (cand_cpu >= 8 && (M - cand_cpu) >= g_npu.min_m) {
                M_cpu = cand_cpu;
                M_npu = M - M_cpu;
            }
        }
    }

    size_t row_floats = static_cast<size_t>(K);
    for (int p = 0; p < np; ++p) row_floats += static_cast<size_t>(n_arr[p]);
    const size_t usable_bytes = proc.iobuf_bytes > 32768 ? proc.iobuf_bytes - 32768 : proc.iobuf_bytes;
    int chunk_m = static_cast<int>(usable_bytes / (row_floats * sizeof(float)));
    if (chunk_m >= 32) chunk_m &= ~15;
    chunk_m = std::max(1, std::min(M_npu, chunk_m));

    const size_t x_stride = x->nb[1] / sizeof(float);
    const size_t y_stride = dst->nb[1] / sizeof(float);
    const float * x_ptr   = reinterpret_cast<const float *>(x->data);
    float * dst_ptr       = reinterpret_cast<float *>(dst->data);

    for (int m0 = 0; m0 < M_npu; m0 += chunk_m) {
        const int mc = std::min(chunk_m, M_npu - m0);
        const bool overlap_cpu = (m0 == 0 && M_cpu > 0);
        const size_t xb = ((static_cast<size_t>(mc) * static_cast<size_t>(K) * sizeof(float)) + 4095ull) & ~4095ull;
        size_t cur_off = xb;
        size_t out_offs[IP540_MAX_GROUP + 1];
        out_offs[0] = 0;
        for (int p = 0; p < np; ++p) {
            out_offs[p + 1] = cur_off;
            const size_t ybp = ((static_cast<size_t>(mc) * static_cast<size_t>(n_arr[p]) * sizeof(float)) + 4095ull) & ~4095ull;
            cur_off += ybp;
        }
        if (cur_off > proc.iobuf_bytes) {
            return false;
        }

        const int r0 = (params->ith * mc) / params->nth;
        const int r1 = ((params->ith + 1) * mc) / params->nth;

        float * in_f32 = reinterpret_cast<float *>(proc.iobuf);
        if (x_stride == static_cast<size_t>(K)) {
            if (r0 < r1) {
                std::memcpy(in_f32 + static_cast<size_t>(r0) * static_cast<size_t>(K),
                            x_ptr + static_cast<size_t>(m0 + r0) * static_cast<size_t>(K),
                            static_cast<size_t>(r1 - r0) * static_cast<size_t>(K) * sizeof(float));
            }
        } else {
            for (int r = r0; r < r1; ++r) {
                std::memcpy(in_f32 + static_cast<size_t>(r) * static_cast<size_t>(K),
                            x_ptr + static_cast<size_t>(m0 + r) * x_stride,
                            static_cast<size_t>(K) * sizeof(float));
            }
        }

        if (params->nth > 1) {
            ggml_barrier(params->threadpool);
        }

        if (overlap_cpu) {
            // Thread 0 kicks NPU RPC asynchronously; ALL 8 CPU cores immediately compute [M_npu, M)
            if (params->ith == 0) {
                ip540_msg m;
                std::memset(&m, 0, sizeof(m));
                m.op = IP540_RUN;
                m.a  = static_cast<uint32_t>(mc);
                m.b  = static_cast<uint32_t>(K);
                m.c  = static_cast<uint32_t>(np);
                m.d  = 1;
                m.off[0] = out_offs[0];
                for (int p = 0; p < np; ++p) {
                    m.ids[p] = wid_arr[p];
                    m.off[1 + p] = out_offs[1 + p];
                }
                kick_async_rpc(proc.fd, m);
                if (y_stride != static_cast<size_t>(N0)) {
                    g_npu.tail_y.resize(static_cast<size_t>(M_cpu) * static_cast<size_t>(N0));
                }
            }

            // Compute CPU tail tokens [M_npu, M) across p = 0..np-1 concurrently with Hexagon NPU
            const float * x_tail = x_ptr + static_cast<size_t>(M_npu) * x_stride;
            for (int p = 0; p < np; ++p) {
                const Fitq2SnapMatrixView & v = w_arr[p]->view;
                if (params->ith == 0) {
                    ggml_fitq2::fitq2_prepare_activations_a8(M_cpu, K, v.rot_in, g_npu.tail_a8, true);
                }
                if (params->nth > 1) ggml_barrier(params->threadpool);

                const int m_pairs = g_npu.tail_a8.m_pairs;
                const int mp0 = (params->ith * m_pairs) / params->nth;
                const int mp1 = ((params->ith + 1) * m_pairs) / params->nth;
                if (mp0 < mp1) {
                    ggml_fitq2::fitq2_quantize_activations_a8_rows(
                        x_tail, x_stride, M_cpu, K, v.rot_in, v.suh_bits,
                        g_npu.tail_a8, 2 * mp0, std::min(M_cpu, 2 * mp1), true);
                }
                if (params->nth > 1) ggml_barrier(params->threadpool);

                float * out_tail = nullptr;
                bool need_strided_copy = false;
                if (p == 0) {
                    if (y_stride == static_cast<size_t>(N0)) {
                        out_tail = dst_ptr + static_cast<size_t>(M_npu) * static_cast<size_t>(N0);
                    } else {
                        out_tail = g_npu.tail_y.data();
                        need_strided_copy = true;
                    }
                } else {
                    const ggml_tensor * fnode = lplan->follower_nodes[static_cast<size_t>(p - 1)];
                    auto fit = g_npu.follower_map.find(fnode);
                    if (fit != g_npu.follower_map.end()) {
                        out_tail = g_npu.group_cache.data() + fit->second.cache_off
                                 + static_cast<size_t>(M_npu) * static_cast<size_t>(n_arr[p]);
                    }
                }

                if (out_tail) {
                    const int nt_total = v.rows_n / 16;
                    const int group_tiles = (v.rot_out >= 16) ? (v.rot_out / 16) : 1;
                    const int n_groups = nt_total / group_tiles;
                    const int g0 = (params->ith * n_groups) / params->nth;
                    const int g1 = ((params->ith + 1) * n_groups) / params->nth;
                    const int nt_b = g0 * group_tiles;
                    const int nt_e = g1 * group_tiles;
                    if (nt_b < nt_e) {
                        ggml_fitq2::ggml_gemm_fitq2_q8_usmmla_range(v, g_npu.tail_a8, out_tail, nt_b, nt_e);
                        if (need_strided_copy) {
                            const size_t r_off = static_cast<size_t>(nt_b) * 16u;
                            const size_t r_cnt = static_cast<size_t>(nt_e - nt_b) * 16u;
                            for (int m = 0; m < M_cpu; ++m) {
                                std::memcpy(
                                    dst_ptr + static_cast<size_t>(M_npu + m) * y_stride + r_off,
                                    out_tail + static_cast<size_t>(m) * static_cast<size_t>(N0) + r_off,
                                    r_cnt * sizeof(float));
                            }
                        }
                    }
                }
                if (params->nth > 1) ggml_barrier(params->threadpool);
            }

            if (params->ith == 0) {
                ip540_msg m{};
                bool ok = false;
                double dt_us = 0.0;
                wait_async_rpc(m, ok, dt_us);
                g_npu.last_call_ok = ok;
                if (!ok) {
                    std::fprintf(stderr,
                        "[snapfit-npu] async IP540_RUN failed (wid=%d proc=%d np=%d M=%d K=%d N=%d st=%d); falling back to CPU\n",
                        wid_arr[0], proc.idx, np, mc, K, n_arr[0], m.status);
                    g_npu.aborted.store(true, std::memory_order_release);
                } else {
                    uint64_t sum_mac = 0;
                    for (int p = 0; p < np; ++p) {
                        sum_mac += static_cast<uint64_t>(mc) * static_cast<uint64_t>(n_arr[p]) * static_cast<uint64_t>(K);
                    }
                    g_npu.calls.fetch_add(1, std::memory_order_relaxed);
                    g_npu.grouped_ops.fetch_add(static_cast<uint64_t>(np), std::memory_order_relaxed);
                    g_npu.macs.fetch_add(sum_mac, std::memory_order_relaxed);
                    g_npu.wall_us.fetch_add(static_cast<uint64_t>(dt_us), std::memory_order_relaxed);
                    g_npu.dsp_us.fetch_add(static_cast<uint64_t>(m.t[1] * 1000.0), std::memory_order_relaxed);
                    g_npu.cpu_split_ops.fetch_add(static_cast<uint64_t>(np), std::memory_order_relaxed);
                    g_npu.cpu_split_toks.fetch_add(static_cast<uint64_t>(M_cpu) * static_cast<uint64_t>(np), std::memory_order_relaxed);
                }
            }
        } else if (params->ith == 0) {
            ip540_msg m;
            std::memset(&m, 0, sizeof(m));
            m.op = IP540_RUN;
            m.a  = static_cast<uint32_t>(mc);
            m.b  = static_cast<uint32_t>(K);
            m.c  = static_cast<uint32_t>(np);
            m.d  = 1;
            m.off[0] = out_offs[0];
            for (int p = 0; p < np; ++p) {
                m.ids[p] = wid_arr[p];
                m.off[1 + p] = out_offs[1 + p];
            }

            const double t0 = now_us();
            const bool ok = rpc(proc.fd, &m);
            const double dt_us = now_us() - t0;

            g_npu.last_call_ok = ok;
            if (!ok) {
                std::fprintf(stderr,
                    "[snapfit-npu] IP540_RUN failed (wid=%d proc=%d np=%d M=%d K=%d N=%d st=%d); falling back to CPU\n",
                    wid_arr[0], proc.idx, np, mc, K, n_arr[0], m.status);
                g_npu.aborted.store(true, std::memory_order_release);
            } else {
                uint64_t sum_mac = 0;
                for (int p = 0; p < np; ++p) {
                    sum_mac += static_cast<uint64_t>(mc) * static_cast<uint64_t>(n_arr[p]) * static_cast<uint64_t>(K);
                }
                g_npu.calls.fetch_add(1, std::memory_order_relaxed);
                g_npu.grouped_ops.fetch_add(static_cast<uint64_t>(np), std::memory_order_relaxed);
                g_npu.macs.fetch_add(sum_mac, std::memory_order_relaxed);
                g_npu.wall_us.fetch_add(static_cast<uint64_t>(dt_us), std::memory_order_relaxed);
                g_npu.dsp_us.fetch_add(static_cast<uint64_t>(m.t[1] * 1000.0), std::memory_order_relaxed);
            }
        }

        if (params->nth > 1) {
            ggml_barrier(params->threadpool);
        }

        if (!g_npu.last_call_ok) {
            return false;
        }

        // Copy primary output p=0 to dst in parallel
        const float * out0 = reinterpret_cast<const float *>(proc.iobuf + out_offs[1]);
        if (y_stride == static_cast<size_t>(N0)) {
            if (r0 < r1) {
                std::memcpy(dst_ptr + static_cast<size_t>(m0 + r0) * static_cast<size_t>(N0),
                            out0 + static_cast<size_t>(r0) * static_cast<size_t>(N0),
                            static_cast<size_t>(r1 - r0) * static_cast<size_t>(N0) * sizeof(float));
            }
        } else {
            for (int r = r0; r < r1; ++r) {
                std::memcpy(dst_ptr + static_cast<size_t>(m0 + r) * y_stride,
                            out0 + static_cast<size_t>(r) * static_cast<size_t>(N0),
                            static_cast<size_t>(N0) * sizeof(float));
            }
        }

        // Copy follower outputs p=1..np-1 to per-graph host cache in parallel
        if (lplan && r0 < r1) {
            for (size_t fi = 0; fi < lplan->follower_nodes.size(); ++fi) {
                const ggml_tensor * fnode = lplan->follower_nodes[fi];
                auto fit = g_npu.follower_map.find(fnode);
                if (fit != g_npu.follower_map.end()) {
                    const int fn = n_arr[fi + 1];
                    const float * src_f = reinterpret_cast<const float *>(proc.iobuf + out_offs[fi + 2]);
                    float * dst_f = g_npu.group_cache.data() + fit->second.cache_off
                                  + static_cast<size_t>(m0 + r0) * static_cast<size_t>(fn);
                    std::memcpy(dst_f, src_f + static_cast<size_t>(r0) * static_cast<size_t>(fn),
                                static_cast<size_t>(r1 - r0) * static_cast<size_t>(fn) * sizeof(float));
                }
            }
        }

        if (params->nth > 1 && (m0 + chunk_m < M_npu)) {
            ggml_barrier(params->threadpool);
        }
    }

    if (lplan && params->ith == 0) {
        for (const ggml_tensor * fnode : lplan->follower_nodes) {
            auto fit = g_npu.follower_map.find(fnode);
            if (fit != g_npu.follower_map.end()) {
                fit->second.completed = true;
            }
        }
    }

    return true;
}

extern "C" bool snapfit_npu_try_mul_mat_id(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst) {

    if (!g_npu.ready.load(std::memory_order_acquire) ||
        g_npu.aborted.load(std::memory_order_relaxed) ||
        g_npu.exp_map.empty()) {
        return false;
    }
    if (!params || !dst || dst->op != GGML_OP_MUL_MAT_ID) return false;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (!w || !x || !ids || !w->data || !x->data || !ids->data || !dst->data) return false;
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
    if (x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return false;

    const int64_t n_ids = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    if (n_tok < g_npu.min_exp_tok || n_ids < 1) return false;

    const auto it_es = g_npu.exp_map.find(w->data);
    if (it_es == g_npu.exp_map.end()) return false;
    const NpuExpertStack & es = it_es->second;
    if (es.K != w->ne[0] || es.N != w->ne[1] || es.n_exp != w->ne[2]) return false;

    NpuProc & proc = g_npu.procs[static_cast<size_t>(es.proc_idx)];
    if (!proc.committed || proc.fd < 0 || !proc.iobuf) return false;

    const int K = es.K;
    const int N = es.N;

    if (params->ith == 0) {
        g_npu.id_hot_pairs.clear();
        g_npu.id_cold_pairs.clear();
        g_npu.id_cold_eids.clear();
        g_npu.id_cold_cnt.assign(static_cast<size_t>(es.n_exp), 0);
        for (int64_t it = 0; it < n_tok; ++it) {
            for (int64_t ie = 0; ie < n_ids; ++ie) {
                const int32_t eid = *reinterpret_cast<const int32_t *>(
                    static_cast<const uint8_t *>(ids->data) + ie * ids->nb[0] + it * ids->nb[1]);
                if (eid < 0 || eid >= es.n_exp) {
                    float * yp = reinterpret_cast<float *>(
                        static_cast<uint8_t *>(dst->data) + ie * dst->nb[1] + it * dst->nb[2]);
                    std::memset(yp, 0, static_cast<size_t>(N) * sizeof(float));
                    continue;
                }
                const int16_t slot = es.eid_to_slot[static_cast<size_t>(eid)];
                if (slot >= 0) {
                    g_npu.id_hot_pairs.push_back(HotIdPair{static_cast<int32_t>(it), static_cast<int32_t>(ie), static_cast<int32_t>(slot)});
                } else {
                    g_npu.id_cold_pairs.push_back(ColdIdPair{static_cast<int32_t>(it), static_cast<int32_t>(ie), eid});
                    if (g_npu.id_cold_cnt[static_cast<size_t>(eid)]++ == 0) {
                        g_npu.id_cold_eids.push_back(eid);
                    }
                }
            }
        }
        if (!g_npu.id_cold_pairs.empty()) {
            g_npu.id_cold_off.assign(static_cast<size_t>(es.n_exp), 0);
            int32_t run_off = 0;
            for (int32_t eid : g_npu.id_cold_eids) {
                g_npu.id_cold_off[static_cast<size_t>(eid)] = run_off;
                run_off += g_npu.id_cold_cnt[static_cast<size_t>(eid)];
            }
            std::vector<int32_t> fill = g_npu.id_cold_off;
            g_npu.id_cold_idx.resize(g_npu.id_cold_pairs.size());
            for (size_t k = 0; k < g_npu.id_cold_pairs.size(); ++k) {
                const int32_t eid = g_npu.id_cold_pairs[k].eid;
                g_npu.id_cold_idx[static_cast<size_t>(fill[static_cast<size_t>(eid)]++)] = static_cast<int32_t>(k);
            }
        }
        g_npu.id_run_ok = true;
    }
    if (params->nth > 1) ggml_barrier(params->threadpool);

    const int P_total = static_cast<int>(g_npu.id_hot_pairs.size());
    if (P_total == 0) return false;

    const size_t bytes_per_pair = sizeof(int32_t) + static_cast<size_t>(K + N) * sizeof(float);
    const size_t usable = proc.iobuf_bytes > 65536 ? proc.iobuf_bytes - 65536 : proc.iobuf_bytes;
    int chunk_p = static_cast<int>(usable / bytes_per_pair);
    if (chunk_p >= 64) chunk_p &= ~31;
    chunk_p = std::max(1, std::min(P_total, chunk_p));

    const uint8_t * ftqg_base = static_cast<const uint8_t *>(w->data);
    const uint32_t * ftqg_offs = reinterpret_cast<const uint32_t *>(ftqg_base + 12);
    const size_t wbytes = ggml_nbytes(w);

    for (int p0 = 0; p0 < P_total; p0 += chunk_p) {
        const int pc = std::min(chunk_p, P_total - p0);
        const size_t off_ix = 0;
        const size_t off_x  = ((static_cast<size_t>(pc) * sizeof(int32_t)) + 4095ull) & ~4095ull;
        const size_t off_y  = off_x + (((static_cast<size_t>(pc) * static_cast<size_t>(K) * sizeof(float)) + 4095ull) & ~4095ull);
        const size_t need   = off_y + static_cast<size_t>(pc) * static_cast<size_t>(N) * sizeof(float);
        if (need > proc.iobuf_bytes) return false;

        int32_t * ix_dst = reinterpret_cast<int32_t *>(proc.iobuf + off_ix);
        float *   x_dst  = reinterpret_cast<float *>(proc.iobuf + off_x);
        const int r0 = (params->ith * pc) / params->nth;
        const int r1 = ((params->ith + 1) * pc) / params->nth;
        for (int r = r0; r < r1; ++r) {
            const HotIdPair & hp = g_npu.id_hot_pairs[static_cast<size_t>(p0 + r)];
            ix_dst[r] = hp.slot;
            const uint8_t * xp = static_cast<const uint8_t *>(x->data)
                               + (static_cast<int64_t>(hp.ie) % x->ne[1]) * x->nb[1]
                               + static_cast<int64_t>(hp.it) * x->nb[2];
            std::memcpy(x_dst + static_cast<size_t>(r) * static_cast<size_t>(K), xp, static_cast<size_t>(K) * sizeof(float));
        }

        if (params->nth > 1) ggml_barrier(params->threadpool);

        double t_send = 0.0;
        bool sent_ok = true;
        if (params->ith == 0) {
            ip540_msg m;
            std::memset(&m, 0, sizeof(m));
            m.op     = IP540_RUNID;
            m.a      = static_cast<uint32_t>(pc);
            m.b      = static_cast<uint32_t>(K);
            m.c      = static_cast<uint32_t>(P_total);
            m.d      = 1;
            m.ids[0] = es.wid;
            m.off[0] = off_x;
            m.off[1] = off_y;
            m.v      = off_ix;
            t_send = now_us();
            sent_ok = (::send(proc.fd, &m, sizeof(m), MSG_NOSIGNAL) == static_cast<ssize_t>(sizeof(m)));
        }

        if (p0 == 0 && !g_npu.id_cold_eids.empty()) {
            thread_local ggml_fitq2::Fitq2A8Activations tl_a8;
            thread_local std::vector<float> tl_x, tl_y;
            const size_t n_ce = g_npu.id_cold_eids.size();
            for (size_t ci = static_cast<size_t>(params->ith); ci < n_ce; ci += static_cast<size_t>(params->nth)) {
                const int32_t eid = g_npu.id_cold_eids[ci];
                const int M_e = g_npu.id_cold_cnt[static_cast<size_t>(eid)];
                const int32_t base_pos = g_npu.id_cold_off[static_cast<size_t>(eid)];
                const uint8_t * slab = ftqg_base + ftqg_offs[eid];
                const size_t sbytes = ftqg_offs[eid + 1] - ftqg_offs[eid];
                if (ftqg_offs[eid + 1] <= ftqg_offs[eid] || ftqg_offs[eid + 1] > wbytes) continue;
                Fitq2SnapMatrixView view{};
                if (!fitq2_snap_validate_matrix_slab(slab, sbytes, &view)) continue;

                if (M_e == 1) {
                    const ColdIdPair & cp = g_npu.id_cold_pairs[static_cast<size_t>(g_npu.id_cold_idx[static_cast<size_t>(base_pos)])];
                    const uint8_t * xp = static_cast<const uint8_t *>(x->data)
                                       + (static_cast<int64_t>(cp.ie) % x->ne[1]) * x->nb[1]
                                       + static_cast<int64_t>(cp.it) * x->nb[2];
                    float * yp = reinterpret_cast<float *>(
                        static_cast<uint8_t *>(dst->data) + static_cast<int64_t>(cp.ie) * dst->nb[1] + static_cast<int64_t>(cp.it) * dst->nb[2]);
                    ggml_fitq2::fitq2_quantize_activations_a8(reinterpret_cast<const float *>(xp), 1, K, view.rot_in, view.suh_bits, tl_a8, false);
                    ggml_fitq2::ggml_vec_dot_fitq2_q8_usdot(view, tl_a8, yp, 0, 1);
                } else {
                    tl_x.resize(static_cast<size_t>(M_e) * static_cast<size_t>(K));
                    tl_y.resize(static_cast<size_t>(M_e) * static_cast<size_t>(N));
                    for (int m = 0; m < M_e; ++m) {
                        const ColdIdPair & cp = g_npu.id_cold_pairs[static_cast<size_t>(g_npu.id_cold_idx[static_cast<size_t>(base_pos + m)])];
                        const uint8_t * xp = static_cast<const uint8_t *>(x->data)
                                           + (static_cast<int64_t>(cp.ie) % x->ne[1]) * x->nb[1]
                                           + static_cast<int64_t>(cp.it) * x->nb[2];
                        std::memcpy(tl_x.data() + static_cast<size_t>(m) * static_cast<size_t>(K), xp, static_cast<size_t>(K) * sizeof(float));
                    }
                    ggml_fitq2::ggml_mul_mat_fitq2_f32(view, tl_x.data(), M_e, tl_y.data(), &tl_a8, 0, 1);
                    for (int m = 0; m < M_e; ++m) {
                        const ColdIdPair & cp = g_npu.id_cold_pairs[static_cast<size_t>(g_npu.id_cold_idx[static_cast<size_t>(base_pos + m)])];
                        float * yp = reinterpret_cast<float *>(
                            static_cast<uint8_t *>(dst->data) + static_cast<int64_t>(cp.ie) * dst->nb[1] + static_cast<int64_t>(cp.it) * dst->nb[2]);
                        std::memcpy(yp, tl_y.data() + static_cast<size_t>(m) * static_cast<size_t>(N), static_cast<size_t>(N) * sizeof(float));
                    }
                }
            }
        }

        if (params->ith == 0) {
            ip540_msg reply{};
            bool ok = sent_ok && (::recv(proc.fd, &reply, sizeof(reply), 0) == static_cast<ssize_t>(sizeof(reply))) && (reply.status >= 0);
            const double dt_us = now_us() - t_send;
            g_npu.id_run_ok = ok;
            if (!ok) {
                std::fprintf(stderr,
                    "[snapfit-npu] IP540_RUNID failed (wid=%d proc=%d P=%d K=%d N=%d st=%d); falling back to CPU\n",
                    es.wid, proc.idx, pc, K, N, reply.status);
                g_npu.aborted.store(true, std::memory_order_release);
            } else {
                g_npu.id_calls.fetch_add(1, std::memory_order_relaxed);
                g_npu.id_pairs.fetch_add(static_cast<uint64_t>(pc), std::memory_order_relaxed);
                g_npu.id_wall_us.fetch_add(static_cast<uint64_t>(dt_us), std::memory_order_relaxed);
                g_npu.id_dsp_us.fetch_add(static_cast<uint64_t>(reply.t[1] * 1000.0), std::memory_order_relaxed);
            }
        }
        if (params->nth > 1) ggml_barrier(params->threadpool);
        if (!g_npu.id_run_ok) return false;

        const float * y_src = reinterpret_cast<const float *>(proc.iobuf + off_y);
        for (int r = r0; r < r1; ++r) {
            const HotIdPair & hp = g_npu.id_hot_pairs[static_cast<size_t>(p0 + r)];
            float * yp = reinterpret_cast<float *>(
                static_cast<uint8_t *>(dst->data) + static_cast<int64_t>(hp.ie) * dst->nb[1] + static_cast<int64_t>(hp.it) * dst->nb[2]);
            std::memcpy(yp, y_src + static_cast<size_t>(r) * static_cast<size_t>(N), static_cast<size_t>(N) * sizeof(float));
        }
        if (params->nth > 1 && (p0 + chunk_p < P_total)) ggml_barrier(params->threadpool);
    }

    return true;
}

extern "C" void snapfit_npu_shutdown(void) {
    std::lock_guard<std::mutex> lock(g_npu.mu);
    shutdown_locked();
}
