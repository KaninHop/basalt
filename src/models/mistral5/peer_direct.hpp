// src/models/mistral5/peer_direct.hpp - a decode window's pairs on the peer cards without the host: the main card's kernels
// store each layer's choices and latent rows into the peer's memory and raise its flag (kernels.hpp, PeerLink); the peer's
// chain for the window, queued before the window runs, takes the flag, computes the experts the peer holds and stores their
// rows and its own flag into the main card's memory.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <memory>
#include <string>

namespace basalt::models::mistral5 {

class PeerDirect {
public:
    /// Null (with `why`) when the cards cannot do it: the host's doorbell then carries the peers' pairs. `rows_cap` is the
    /// widest window the model runs; the buffers take kPeerRowsBase rows at least and kPeerRows at most.
    static std::unique_ptr<PeerDirect> make(core::ExpertTier& tier, const Geometry& g, int rows_cap, std::string& why);
    ~PeerDirect();
    /// The layers 0 .. layers() - 1 go card to card.
    int layers() const;
    /// True when peer card `card` (index into tier.peers()) runs card to card.
    bool owns_card(int card) const;
    /// The widest window (rows) that goes card to card.
    int rows() const;
    /// The peer card's blob of (layer, e), null when it does not hold the expert (or the main card does); true when that changed.
    bool set(int layer, int e, int card, const uint8_t* blob);
    /// The tables set so far to the cards, once they changed (`sync`: and wait for them).
    bool push(cudaStream_t main, bool sync, std::string& err);
    /// Has every peer card's chain for a window of `rows` rows queued by a thread of its own (the launches may wait on the
    /// cards, which the caller's thread must not: it serves the doorbell); `settle` waits until they are queued.
    bool post(int rows, std::string& err);
    /// While a prompt shares these devices, queue each layer only once its send is on the main stream.
    void launch_layer(int layer, int rows, cudaStream_t main);
    void join_layer(int layer, cudaStream_t main);
    bool settle(std::string& err);
    /// True when every peer card already holds a built graph for `rows`.
    bool cached(int rows) const;
    PeerLink link(int layer) const;
    /// After a window's launch: waits (on `main`) for each peer's last layer, so the next window finds the buffers free.
    void end(cudaStream_t main);
    /// True when compressed Q8_1 outbound + BF16 inbound peer exchange is active.
    bool compressed() const;
    /// A wait gave up: its number, else 0.
    int lost() const;

private:
    PeerDirect();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
