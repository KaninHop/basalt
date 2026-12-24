// src/models/mistral5/peer_direct.cpp - see peer_direct.hpp.
#include "models/mistral5/peer_direct.hpp"
#include "models/mistral5/peer_graph_cache.hpp"

#include <stdexcept>

#include "basalt/core/card_link.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

struct PeerDirect::Impl {
    // one peer card: its words and buffers (per layer where a window's choices and rows differ), its stream, and one graph
    // of its chain per window shape
    struct Side {
        int dev = -1;
        bool colmajor_down = false;
        cudaStream_t stream = nullptr;
        cudaEvent_t returned = nullptr;
        unsigned long long *go = nullptr, *last = nullptr, *tab = nullptr, *ptr = nullptr;
        int32_t *ids = nullptr, *start = nullptr, *ng = nullptr, *dst = nullptr, *tok = nullptr;
        float *lat = nullptr, *out = nullptr;
        uint8_t *exq = nullptr, *scr = nullptr;
        unsigned* arrive = nullptr;
        volatile int32_t* lost = nullptr;   // the mapped word, as this card sees it
        std::vector<void*> bufs;
        std::vector<int> layers;
        unsigned long long* h_tab = nullptr;   // pinned staging of this card's table
        struct Exec {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            uint64_t used = 0;   // the launch count when last launched
        };
        std::map<int, Exec> graphs;   // by rows, at most kMaxGraphs
        uint64_t tick = 0;
    };
    // A chain's graph is built the first time its row count runs and the least recently used one goes at the cap: a graph
    // of a chain costs a few MiB of its card (logged at the first), and batch windows take any row count up to rcap. Past
    // kPeerRowsBase rows every count may keep its graph (the row counts of drafted windows differ from round to round), and
    // a card that runs short of free memory drops the least recently launched ones first, down to kGraphsKept, so the graphs
    // never take what its other buffers need.
    size_t max_graphs = 12;                 // every row count's when windows may be wider than kPeerRowsBase
    static constexpr size_t kGraphsKept = 12;                  // what stays when a card is short of memory
    static constexpr size_t kGraphFloor = 160ull << 20;        // a card's free bytes below which a graph's built only after one goes
    int n_moe = 0, E = 0, k = 0, LT = 0, main_dev = 0;
    int rcap = kPeerRows, pcap = kPeerRows * 16;   // the widest window the buffers take, and its pairs
    bool comp = false;
    size_t q8_row_bytes = 0;
    bk::NativeExpertLayout L;
    unsigned long long *done = nullptr, *sent = nullptr;
    unsigned* arrive = nullptr;
    float* rows = nullptr;
    uint8_t* has = nullptr;
    int32_t* lost_h = nullptr;               // mapped host word
    volatile int32_t* lost = nullptr;        // as the main card sees it
    std::vector<void*> bufs;
    uint8_t* h_has = nullptr;                // pinned staging of the main card's table
    std::vector<uint8_t> cur_has;            // the main card's table: 0, or the slot (1, 2) of the link's card computing the expert
    std::vector<unsigned long long> cur_ptab;   // the home card's blob of each expert, as set
    bool dirty = true;
    // Split homes (the tier's PeerSplit): every card holds a share of every layer's experts, so every card runs a chain in every
    // layer and each expert is computed by the card that holds it.
    std::vector<int8_t> cur_card;            // [layer * E + e] the card holding the expert (as set)
    std::vector<int> home_of;                // [layer] the layer's prompt-share side index (-1: non-P2P)
    std::vector<int> card_to_side;           // [tier peer index] index into sides (-1: non-P2P)
    std::vector<Side> sides;
    cudaEvent_t sent_event = nullptr;
    // the thread that queues the chains of a window: one request at a time
    std::thread th;
    std::atomic<int> req{0};
    std::atomic<uint64_t> cached_lo{0}, cached_hi{0};
    std::atomic<bool> quit{false}, sleeping{false}, bad{false};

    void mark_cached(int rows, bool on) {
        if (rows < 1 || rows > 128) return;
        const int bit = rows - 1;
        const uint64_t mask = 1ull << (bit & 63);
        std::atomic<uint64_t>& word = bit < 64 ? cached_lo : cached_hi;
        if (on) word.fetch_or(mask, std::memory_order_release);
        else word.fetch_and(~mask, std::memory_order_release);
    }
    std::mutex mu;
    std::condition_variable cv;
    std::string launch_err;

    ~Impl() {
        if (th.joinable()) {
            quit.store(true);
            {
                std::lock_guard<std::mutex> lk(mu);
                cv.notify_all();
            }
            th.join();
        }
        for (Side& s : sides) {
            if (s.dev < 0) continue;
            core::OnDevice on(s.dev);
            if (s.stream) cudaStreamSynchronize(s.stream);
            for (auto& [n, e] : s.graphs) {
                if (e.exec) cudaGraphExecDestroy(e.exec);
                if (e.graph) cudaGraphDestroy(e.graph);
            }
            s.graphs.clear();
            for (void* b : s.bufs) cudaFree(b);
            if (s.returned) cudaEventDestroy(s.returned);
            if (s.stream) cudaStreamDestroy(s.stream);
        }
        for (void* b : bufs) cudaFree(b);
        if (sent_event) cudaEventDestroy(sent_event);
        if (h_has) cudaFreeHost(h_has);
        for (Side& s : sides)
            if (s.h_tab) cudaFreeHost(s.h_tab);
        if (lost_h) cudaFreeHost(lost_h);
        (void) cudaGetLastError();
    }

    template <class T>
    bool take(std::vector<void*>& from, T*& p, size_t n, std::string& err) {
        void* v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(n * sizeof(T), 16)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "no room for the peer exchange's buffers";
            return false;
        }
        from.push_back(v);
        p = static_cast<T*>(v);
        return true;
    }

    unsigned long long* done_of(size_t si) const { return done + si * (size_t) n_moe * kPeerFlagStride; }
    float* rows_of(size_t si) const { return rows + si * (size_t) pcap * LT; }

    bool active(size_t si, int l) const { return std::binary_search(sides[si].layers.begin(), sides[si].layers.end(), l); }
    // the cards that take part in the layer, its home first (it has the heavier chain: its flag rises first)
    std::vector<size_t> order(int l) const {
        std::vector<size_t> o;
        const int h = home_of[(size_t) l];
        if (h >= 0 && active((size_t) h, l)) o.push_back((size_t) h);
        for (size_t i = 0; i < sides.size(); ++i)
            if ((int) i != h && active(i, l)) o.push_back(i);
        return o;
    }
    // the position among them
    int slot_of(size_t si, int l) const {
        const std::vector<size_t> o = order(l);
        return (int) (std::find(o.begin(), o.end(), si) - o.begin());
    }

    PeerLink link(int l) const {
        PeerLink x;
        x.sent = sent + l;
        x.arrive = arrive;
        x.has = has + (size_t) l * E;
        x.lost = lost;
        x.bf16_rows = comp ? 1 : 0;
        int slot = 0;
        for (const size_t i : order(l)) {
            if (slot >= kPeerMaxSides) break;
            const Side& s = sides[i];
            PeerSide& ps = x.sides[slot++];
            ps.go = s.go + (size_t) l * kPeerFlagStride;
            ps.ids = s.ids + (size_t) l * pcap;
            ps.lat = comp ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s.lat) + (size_t) l * rcap * q8_row_bytes)
                          : (s.lat + (size_t) l * rcap * LT);
            ps.done = done_of(i) + (size_t) l * kPeerFlagStride;
            ps.rows = rows_of(i);
        }
        x.n_peers = slot;
        return x;
    }

    PeerChain chain_of(const Side& s, int l, bool live) const {
        const size_t si = (size_t) (&s - sides.data());
        PeerChain c;
        c.go = s.go + (size_t) l * kPeerFlagStride;
        c.last = s.last + l;
        c.done = done_of(si) + (size_t) l * kPeerFlagStride;
        c.lost = s.lost;
        c.arrive = s.arrive;
        c.layer = l;
        c.live = live ? 1 : 0;
        return c;
    }

    // On the peer's device: its chain for `n` rows on its stream (live: with the waits and stores; else only the launches,
    // which load every kernel before any of them spins).
    bool enqueue(Side& s, int n, bool live, std::string& err, int only = -1) {
        const int pairs = n * k;
        bk::PdlScope plain(false);
        const bool dep = bk::native_grouped_set_dependents(false);
        try {
            for (int l : s.layers) {
                if (only >= 0 && only != l) continue;
                const PeerChain c = chain_of(s, l, live);
                peer_take(c, s.stream);
                const uint8_t* exq_in = s.exq;
                if (comp) {
                    exq_in = reinterpret_cast<const uint8_t*>(s.lat) + (size_t) l * rcap * q8_row_bytes;
                } else {
                    // the main card's quantizer (native_quantize_q8_1 is built with fast math): match lead_fm=true
                    bk::quantize_q8_1_rows(s.lat + (size_t) l * rcap * LT, n, LT, s.exq, s.stream, /*lead_fm=*/true);
                }
                bk::moe_plan(s.ids + (size_t) l * pcap, n, k, E, s.tab + (size_t) l * E, s.ptr, s.start, s.ng, s.dst, s.tok,
                             s.stream);
                bk::NativeExpertLayout Ls = L;
                Ls.colmajor_down = s.colmajor_down;
                bk::native_expert_grouped(Ls, s.ptr, s.start, s.ng, s.dst, s.tok, std::min(pairs, E), pairs, exq_in, s.scr, s.out,
                                          s.stream, std::min<int64_t>(pairs, core::policy::peer_groups(n)));
                peer_return(c, s.out, rows_of((size_t) (&s - sides.data())), s.dst, s.start, s.ng, pairs, LT, s.stream, comp);
            }
        } catch (const std::exception& e) {
            bk::native_grouped_set_dependents(dep);
            err = std::string("mistral5 peer exchange: ") + e.what();
            return false;
        }
        bk::native_grouped_set_dependents(dep);
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            err = std::string("mistral5 peer exchange: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // The chain's kernels for `n` rows launched once over an empty plan (no waits, no stores): their modules load before any chain
    // waits beside them.
    bool warm(Side& s, int n, std::string& err) {
        core::OnDevice on(s.dev);
        if (!enqueue(s, n, false, err)) return false;
        if (const cudaError_t ce = cudaStreamSynchronize(s.stream); ce != cudaSuccess) {
            err = std::string("mistral5 peer exchange: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    bool build(Side& s, int n, std::string& err) {
        core::OnDevice on(s.dev);
        size_t free0 = 0, free1 = 0, total = 0;
        cudaMemGetInfo(&free0, &total);
        if (const cudaError_t ce = cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal); ce != cudaSuccess) {
            err = std::string("mistral5 peer exchange: capture: ") + cudaGetErrorString(ce);
            return false;
        }
        const bool ok = enqueue(s, n, true, err);
        Side::Exec e;
        cudaError_t ce = cudaStreamEndCapture(s.stream, &e.graph);
        if (ce == cudaSuccess && ok) ce = cudaGraphInstantiate(&e.exec, e.graph, nullptr, nullptr, 0);
        // uploaded now, so that a launch never has anything left to set up beside a chain that waits
        if (ce == cudaSuccess && ok) ce = cudaGraphUpload(e.exec, s.stream);
        if (ce == cudaSuccess && ok) ce = cudaStreamSynchronize(s.stream);
        if (!ok || ce != cudaSuccess) {
            if (ok) err = std::string("mistral5 peer exchange: graph: ") + cudaGetErrorString(ce);
            if (e.exec) cudaGraphExecDestroy(e.exec);
            if (e.graph) cudaGraphDestroy(e.graph);
            return false;
        }
        cudaMemGetInfo(&free1, &total);
        if (s.graphs.empty() && !graph_logged) {
            graph_logged = true;
            basalt::log::info("basalt mistral5", "peer exchange: a chain's graph takes %.1f MiB of card %d (at most %zu kept)",
                              (double) (free0 > free1 ? free0 - free1 : 0) / 1048576.0, s.dev, max_graphs);
        }
        s.graphs.emplace(n, e);
        return true;
    }
    bool graph_logged = false;

    bool launch(int rows, std::string& err) {
        // Pass 1: build any missing graphs across all peers before launching any chain,
        // so a slower card's graph build never stalls behind another card's spin-wait.
        for (Side& s : sides) {
            if (s.graphs.find(rows) != s.graphs.end()) continue;
            const auto drop_oldest = [&] {   // the least recently launched goes (its last launch is done with: the exec's destroy waits)
                auto old = s.graphs.begin();
                for (auto j = s.graphs.begin(); j != s.graphs.end(); ++j)
                    if (j->second.used < old->second.used) old = j;
                mark_cached(old->first, false);
                core::OnDevice on(s.dev);
                cudaGraphExecDestroy(old->second.exec);
                cudaGraphDestroy(old->second.graph);
                s.graphs.erase(old);
            };
            if (s.graphs.size() >= max_graphs) drop_oldest();
            while (s.graphs.size() > kGraphsKept) {
                size_t free_b = 0, total = 0;
                {
                    core::OnDevice on(s.dev);
                    if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) (void) cudaGetLastError();
                }
                if (free_b == 0 || free_b >= kGraphFloor) break;
                drop_oldest();
            }
            if (!build(s, rows, err)) return false;
        }
        mark_cached(rows, true);
        // Pass 2: launch every peer card's chain together.
        for (Side& s : sides) {
            auto it = s.graphs.find(rows);
            if (it == s.graphs.end()) {
                // Evict the least recently launched graph. Its buffers stay alive until the side's stream drains.
                const auto drop_oldest = [&] {
                    auto old = s.graphs.begin();
                    for (auto j = s.graphs.begin(); j != s.graphs.end(); ++j)
                        if (j->second.used < old->second.used) old = j;
                    core::OnDevice on(s.dev);
                    cudaGraphExecDestroy(old->second.exec);
                    cudaGraphDestroy(old->second.graph);
                    s.graphs.erase(old);
                };
                const auto query_free = [&](size_t& free_b) {
                    size_t total = 0;
                    core::OnDevice on(s.dev);
                    if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) {
                        (void) cudaGetLastError();
                        return false;
                    }
                    return true;
                };
                evict_peer_graphs(s.graphs.size(), max_graphs, kGraphsKept, kGraphFloor, query_free, drop_oldest);
                if (!build(s, rows, err)) return false;
                it = s.graphs.find(rows);
            }
            it->second.used = ++s.tick;
            core::OnDevice on(s.dev);
            if (const cudaError_t ce = cudaGraphLaunch(it->second.exec, s.stream); ce != cudaSuccess) {
                err = std::string("mistral5 peer exchange: launch: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }

    // The tables the cards and the main card read, from the experts' blobs and the cards holding them.
    void derive() {
        const size_t n = (size_t) n_moe * E;
        for (Side& s : sides) std::fill(s.h_tab, s.h_tab + n, 0ull);
        for (int l = 0; l < n_moe; ++l)
            for (int e = 0; e < E; ++e) {
                const size_t i = (size_t) l * E + e;
                uint8_t v = 0;
                if (cur_ptab[i]) {
                    const size_t si = (size_t) cur_card[i];
                    sides[si].h_tab[i] = cur_ptab[i];
                    v = (uint8_t) (slot_of(si, l) + 1);
                }
                cur_has[i] = v;
            }
    }

    // Spins for a while after a request (the next window is a few ms away), then sleeps.
    void run() {
        auto last = std::chrono::steady_clock::now();
        for (;;) {
            if (const int r = req.load(std::memory_order_acquire)) {
                std::string e;
                if (!launch(r, e)) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (launch_err.empty()) launch_err = e;
                    bad.store(true);
                }
                req.store(0, std::memory_order_release);
                last = std::chrono::steady_clock::now();
                continue;
            }
            if (quit.load()) return;
            if (std::chrono::steady_clock::now() - last < std::chrono::milliseconds(20)) {
                basalt::platform::cpu_relax();
                continue;
            }
            std::unique_lock<std::mutex> lk(mu);
            sleeping.store(true);
            cv.wait_for(lk, std::chrono::milliseconds(1), [&] { return req.load() != 0 || quit.load(); });
            sleeping.store(false);
        }
    }
};

PeerDirect::PeerDirect() : impl_(std::make_unique<Impl>()) {}
PeerDirect::~PeerDirect() = default;

int PeerDirect::layers() const { return impl_->n_moe; }
int PeerDirect::rows() const { return impl_->rcap; }
std::unique_ptr<PeerDirect> PeerDirect::make(core::ExpertTier& tier, const Geometry& g, int rows_cap, std::string& why) {
    const auto& peers = tier.peers();
    if (peers.empty()) {
        why = "no second card";
        return nullptr;
    }
    if (g.n_moe <= 0 || g.n_used * kPeerRows > kPeerPairs || g.n_latent % 4 != 0) {
        why = "the geometry does not fit";
        return nullptr;
    }
    std::unique_ptr<PeerDirect> out(new PeerDirect());
    Impl& p = *out->impl_;
    p.n_moe = g.n_moe, p.E = g.n_expert, p.k = g.n_used, p.LT = g.n_latent;
    p.rcap = std::max(kPeerRowsBase, std::min(rows_cap, kPeerRows)), p.pcap = p.rcap * 16;
    p.q8_row_bytes = (size_t) (p.LT / 32) * 36;
    const char* comp_env = std::getenv("MISTRAL5_PEER_DIRECT_COMP");
    p.comp = !(comp_env && std::strcmp(comp_env, "0") == 0) && (p.LT % 32 == 0) && ((p.q8_row_bytes & 3) == 0);
    if (cudaGetDevice(&p.main_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "no current card";
        return nullptr;
    }
    p.card_to_side.assign(peers.size(), -1);
    for (size_t c = 0; c < peers.size(); ++c) {
        const int dev = peers[c]->device();
        if (!core::enable_peer_access_pair(p.main_dev, dev) || !core::enable_peer_access_pair(dev, p.main_dev)) {
            basalt::log::info("basalt mistral5", "peer exchange: card %d has no bidirectional P2P with card %d; using host doorbell for it",
                              dev, p.main_dev);
            continue;
        }
        Impl::Side s;
        s.dev = dev;
        s.colmajor_down = tier.peer_sparse_down(c);
        p.card_to_side[c] = (int) p.sides.size();
        p.sides.push_back(std::move(s));
    }
    if (p.sides.empty()) {
        why = "no peer card can reach the main card";
        return nullptr;
    }
    p.home_of.assign((size_t) p.n_moe, -1);
    for (int l = 0; l < p.n_moe; ++l) {
        const int c = tier.peer_card_index(l);
        if (c < 0 || (size_t) c >= peers.size()) {
            why = "layer " + std::to_string(l) + " has no second card";
            return nullptr;
        }
        const int si = p.card_to_side[(size_t) c];
        p.home_of[(size_t) l] = si;
        if (si >= 0) p.sides[(size_t) si].layers.push_back(l);
    }
    if (tier.peer_split().on()) {   // every card holds a share of every layer: every layer runs a chain on each P2P card
        if (p.sides.size() > (size_t) kPeerMaxSides) {
            why = "more than " + std::to_string(kPeerMaxSides) + " second cards share a layer";
            return nullptr;
        }
        for (Impl::Side& s : p.sides) {
            s.layers.resize((size_t) p.n_moe);
            for (int l = 0; l < p.n_moe; ++l) s.layers[(size_t) l] = l;
        }
    }
    for (Impl::Side& s : p.sides) {
        // The batched copy in the probe cannot run on the legacy null stream.
        bool link_ok = false;
        {
            core::OnDevice on(p.main_dev);
            link_ok = core::peer_copy_verified(s.dev, cudaStreamPerThread);
        }
        if (link_ok) {
            core::OnDevice on(s.dev);
            link_ok = core::peer_copy_verified(p.main_dev, cudaStreamPerThread);
        }
        if (!link_ok) {
            why = "peer copy check failed between cards " + std::to_string(p.main_dev) + " and " + std::to_string(s.dev);
            return nullptr;
        }
    }
    const size_t tab_n = (size_t) p.n_moe * p.E;
    const size_t q8 = (size_t) p.rcap * (size_t) (p.LT / 32) * 36;
    p.L = bk::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(p.L, g.clamp);
    p.L.colmajor_down = false;
    // the main card's words and rows
    bool ok = cudaHostAlloc((void**) &p.lost_h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
              cudaHostAlloc((void**) &p.h_has, tab_n, cudaHostAllocDefault) == cudaSuccess;
    for (Impl::Side& s : p.sides) {
        ok = ok && cudaHostAlloc((void**) &s.h_tab, tab_n * 8, cudaHostAllocDefault) == cudaSuccess;
        if (ok) std::memset(s.h_tab, 0, tab_n * 8);
    }
    if (!ok) {
        (void) cudaGetLastError();
        why = "no pinned room for the tables";
        return nullptr;
    }
    *p.lost_h = 0;
    std::memset(p.h_has, 0, tab_n);
    p.cur_has.assign(tab_n, 0);
    p.cur_ptab.assign(tab_n, 0);
    p.cur_card.assign(tab_n, 0);
    ok = p.take(p.bufs, p.done, p.sides.size() * (size_t) p.n_moe * kPeerFlagStride, why) && p.take(p.bufs, p.sent, (size_t) p.n_moe, why) &&
         p.take(p.bufs, p.arrive, 1, why) && p.take(p.bufs, p.rows, p.sides.size() * (size_t) p.pcap * p.LT, why) && p.take(p.bufs, p.has, tab_n, why);
    if (!ok) return nullptr;
    if (cudaMemset(p.done, 0, p.sides.size() * (size_t) p.n_moe * kPeerFlagStride * 8) != cudaSuccess || cudaMemset(p.sent, 0, (size_t) p.n_moe * 8) != cudaSuccess ||
        cudaMemset(p.arrive, 0, 4) != cudaSuccess || cudaMemset(p.rows, 0, p.sides.size() * (size_t) p.pcap * p.LT * 4) != cudaSuccess ||
        cudaMemset(p.has, 0, tab_n) != cudaSuccess || cudaHostGetDevicePointer((void**) &p.lost, p.lost_h, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "cannot clear the main card's words";
        return nullptr;
    }
    if (cudaEventCreateWithFlags(&p.sent_event, cudaEventDisableTiming) != cudaSuccess) {
        why = "cannot create a peer send event";
        return nullptr;
    }
    // each peer card's
    for (Impl::Side& s : p.sides) {
        core::OnDevice on(s.dev);
        const size_t pairs = p.pcap;
        ok = p.take(s.bufs, s.go, (size_t) p.n_moe * kPeerFlagStride, why) && p.take(s.bufs, s.last, (size_t) p.n_moe, why) &&
             p.take(s.bufs, s.tab, tab_n, why) && p.take(s.bufs, s.ptr, pairs, why) && p.take(s.bufs, s.ids, (size_t) p.n_moe * pairs, why) &&
             p.take(s.bufs, s.start, pairs + 2, why) && p.take(s.bufs, s.ng, 4, why) && p.take(s.bufs, s.dst, pairs, why) &&
             p.take(s.bufs, s.tok, pairs, why) && p.take(s.bufs, s.lat, (size_t) p.n_moe * p.rcap * p.LT, why) &&
             p.take(s.bufs, s.out, pairs * p.LT, why) && p.take(s.bufs, s.exq, q8 + 256, why) &&
             p.take(s.bufs, s.scr, bk::native_expert_scratch_bytes(p.L, (int64_t) p.rcap * p.k) + 256, why) && p.take(s.bufs, s.arrive, 1, why);
        if (!ok) return nullptr;
        if (cudaMemset(s.go, 0, (size_t) p.n_moe * kPeerFlagStride * 8) != cudaSuccess || cudaMemset(s.last, 0, (size_t) p.n_moe * 8) != cudaSuccess ||
            cudaMemset(s.tab, 0, tab_n * 8) != cudaSuccess || cudaMemset(s.ids, 0xff, (size_t) p.n_moe * pairs * 4) != cudaSuccess ||
            cudaMemset(s.lat, 0, (size_t) p.n_moe * p.rcap * p.LT * 4) != cudaSuccess || cudaMemset(s.arrive, 0, 4) != cudaSuccess ||
            cudaMemset(s.ng, 0, 4) != cudaSuccess || cudaMemset(s.exq, 0, q8) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &s.lost, p.lost_h, 0) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.returned, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            why = "cannot set up the peer card's words";
            return nullptr;
        }
    }
    // every kernel of every chain loaded before any of them waits; the graphs come with the row counts that run
    for (Impl::Side& s : p.sides)
        for (int n = 1; n <= p.rcap; ++n)
            if (!p.warm(s, n, why)) return nullptr;
    if (p.rcap > kPeerRowsBase) p.max_graphs = (size_t) p.rcap;   // the row counts of drafted windows differ from round to round
    // the main card's own kernels once over scratch words, before any chain waits (a kernel first launched beside a waiting
    // one may wait for it to end while it waits for the launch)
    {
        PeerLink w;
        int32_t* ids = nullptr;
        float* lat = nullptr;
        unsigned long long* words = nullptr;
        unsigned* count = nullptr;
        ok = p.take(p.bufs, ids, p.pcap, why) && p.take(p.bufs, lat, (size_t) p.rcap * p.LT, why) &&
             p.take(p.bufs, words, 3 * kPeerFlagStride, why) && p.take(p.bufs, count, 1, why);
        if (!ok) return nullptr;
        if (cudaMemset(ids, 0xff, p.pcap * 4) != cudaSuccess || cudaMemset(words, 0, 3 * kPeerFlagStride * 8) != cudaSuccess ||
            cudaMemset(count, 0, 4) != cudaSuccess) {
            (void) cudaGetLastError();
            why = "cannot clear the main card's scratch words";
            return nullptr;
        }
        w.n_peers = 1;
        w.sides[0] = {words, ids, lat, words + 2 * kPeerFlagStride, p.rows};
        w.sent = words + kPeerFlagStride;
        w.arrive = count;
        w.has = p.has;
        w.lost = p.lost;
        w.bf16_rows = p.comp ? 1 : 0;
        peer_wait(w, nullptr);   // before the send: its count is still 0
        if (p.comp) peer_send_q8(w, ids, lat, 1, p.k, (int) p.q8_row_bytes, nullptr);
        else peer_send(w, ids, lat, 1, p.k, p.LT, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            why = "the main card's exchange kernels failed";
            return nullptr;
        }
    }
    p.th = std::thread([&p] { p.run(); });
    basalt::log::info("basalt mistral5", "peer exchange: %d layers' pairs on %zu of %zu second card%s go card to card (windows of 1..%d rows%s)",
                      p.n_moe, p.sides.size(), peers.size(), peers.size() == 1 ? "" : "s", p.rcap,
                      p.comp ? ", Q8_1/BF16 compressed" : "");
    return out;
}

bool PeerDirect::owns_card(int card) const {
    return card >= 0 && (size_t) card < impl_->card_to_side.size() && impl_->card_to_side[(size_t) card] >= 0;
}
bool PeerDirect::set(int layer, int e, int card, const uint8_t* blob) {
    Impl& p = *impl_;
    if (layer < 0 || layer >= p.n_moe) return false;
    const size_t i = (size_t) layer * p.E + e;
    if (blob != nullptr && (card < 0 || (size_t) card >= p.card_to_side.size())) return false;
    const int si = blob != nullptr ? p.card_to_side[(size_t) card] : -1;
    const unsigned long long a = si >= 0 ? (unsigned long long) blob : 0ull;
    const int8_t c_val = (int8_t) (si >= 0 ? si : 0);
    if (p.cur_ptab[i] == a && p.cur_card[i] == c_val) return false;
    p.cur_ptab[i] = a;
    p.cur_card[i] = c_val;
    p.dirty = true;
    return true;
}

bool PeerDirect::push(cudaStream_t main, bool sync, std::string& err) {
    Impl& p = *impl_;
    if (!p.dirty) return true;
    const size_t n = (size_t) p.n_moe * p.E;
    // the last window's chains are done with the staging once their streams are
    for (Impl::Side& s : p.sides) {
        core::OnDevice on(s.dev);
        if (const cudaError_t ce = cudaStreamSynchronize(s.stream); ce != cudaSuccess) {
            err = std::string("mistral5 peer exchange: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    p.derive();
    std::memcpy(p.h_has, p.cur_has.data(), n);
    cudaError_t ce = cudaMemcpyAsync(p.has, p.h_has, n, cudaMemcpyHostToDevice, main);
    for (Impl::Side& s : p.sides) {
        if (ce != cudaSuccess) break;
        core::OnDevice on(s.dev);
        ce = cudaMemcpyAsync(s.tab, s.h_tab, n * 8, cudaMemcpyHostToDevice, s.stream);
    }
    if (ce == cudaSuccess && sync) {
        ce = cudaStreamSynchronize(main);
        for (Impl::Side& s : p.sides) {
            if (ce != cudaSuccess) break;
            core::OnDevice on(s.dev);
            ce = cudaStreamSynchronize(s.stream);
        }
    }
    if (ce != cudaSuccess) {
        err = std::string("mistral5 peer exchange: tables: ") + cudaGetErrorString(ce);
        return false;
    }
    p.dirty = false;
    return true;
}

// A whole-window peer graph can spin on a future send while the prompt needs those same
// resources to finish a collective. Order the same kernels with per-layer events during overlap.
// Each wait captures the current record before the next layer reuses the event.
void PeerDirect::launch_layer(int layer, int rows, cudaStream_t main) {
    Impl& p = *impl_;
    if (cudaEventRecord(p.sent_event, main) != cudaSuccess) throw std::runtime_error("peer send event failed");
    for (size_t i = 0; i < p.sides.size(); ++i) {
        if (!p.active(i, layer)) continue;
        Impl::Side& s = p.sides[i];
        core::OnDevice on(s.dev);
        std::string err;
        if (cudaStreamWaitEvent(s.stream, p.sent_event, 0) != cudaSuccess ||
            !p.enqueue(s, rows, true, err, layer) || cudaEventRecord(s.returned, s.stream) != cudaSuccess)
            throw std::runtime_error(err.empty() ? "peer layer event failed" : err);
    }
}

void PeerDirect::join_layer(int layer, cudaStream_t main) {
    Impl& p = *impl_;
    for (size_t i = 0; i < p.sides.size(); ++i)
        if (p.active(i, layer) && cudaStreamWaitEvent(main, p.sides[i].returned, 0) != cudaSuccess)
            throw std::runtime_error("peer return event failed");
}

bool PeerDirect::post(int rows, std::string& err) {
    Impl& p = *impl_;
    if (p.bad.load()) {
        std::lock_guard<std::mutex> lk(p.mu);
        err = p.launch_err;
        return false;
    }
    p.req.store(rows, std::memory_order_release);
    if (p.sleeping.load()) {
        std::lock_guard<std::mutex> lk(p.mu);
        p.cv.notify_one();
    }
    return true;
}

bool PeerDirect::settle(std::string& err) {
    Impl& p = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    while (p.req.load(std::memory_order_acquire) != 0) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(30)) {
            err = "mistral5 peer exchange: the chains were not queued";
            return false;
        }
        basalt::platform::cpu_relax();
    }
    if (p.bad.load()) {
        std::lock_guard<std::mutex> lk(p.mu);
        err = p.launch_err;
        return false;
    }
    return true;
}

bool PeerDirect::cached(int rows) const {
    if (rows < 1 || rows > 128) return false;
    const int bit = rows - 1;
    const std::atomic<uint64_t>& word = bit < 64 ? impl_->cached_lo : impl_->cached_hi;
    return (word.load(std::memory_order_acquire) & (1ull << (bit & 63))) != 0;
}

PeerLink PeerDirect::link(int layer) const { return impl_->link(layer); }

void PeerDirect::end(cudaStream_t main) {
    const Impl& p = *impl_;
    for (const Impl::Side& s : p.sides)
        if (!s.layers.empty()) peer_wait(p.link(s.layers.back()), main);
}

bool PeerDirect::compressed() const { return impl_->comp; }

int PeerDirect::lost() const { return *(const volatile int32_t*) impl_->lost_h; }

}  // namespace basalt::models::mistral5
