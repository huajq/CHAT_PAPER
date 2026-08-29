#ifndef CHAT_BASE_ANCHOR_CATALOG_HPP
#define CHAT_BASE_ANCHOR_CATALOG_HPP

// Task 7D-2: the typed two-byte anchor catalog of one base shard.
//
// A BaseAnchorCatalog enumerates exactly the two-byte ART anchors
// (ArtAnchor{high, second}) whose keys route to one requested shard, derived
// exclusively through ShardMap::route() — no numeric-ID band arithmetic is
// copied from CHAT_OLD. Routing uniqueness holds by construction: every
// anchor appears in exactly one shard's catalog, because route() maps each
// non-negative key to exactly one ShardPlacement. Each entry also carries
// the cooperative node of the routed placement, so a CN can prove that an
// incoming InstallTask targets a (shard, anchor) pair it actually owns
// without re-walking the ShardMap.
//
// build() enumerates high bytes 0..127 (the non-negative int64 key half) and
// probes route(high << 56); every owned high byte contributes all 256 second
// bytes. Entries are stored in ascending (high, second) order, so find() is
// a plain binary search. ShardMap guarantees shard ids are contiguous from
// zero, so every anchor of one shard observes the same ShardPlacement record
// and therefore the same cooperative node.

#include "chat/stable.hpp"
#include "chat/topology.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chat {

struct BaseAnchorCatalogEntry {
    ShardId shard;
    CooperativeNodeId cooperative_node;
    ArtAnchor anchor;
};

class BaseAnchorCatalog {
public:
    // Throws std::out_of_range when `shard` is outside `shardMap` (via
    // ShardMap::placement).
    static BaseAnchorCatalog build(const ShardMap& shardMap, ShardId shard);

    // The entry for `anchor`, or std::out_of_range when the anchor does not
    // route to this catalog's shard.
    const BaseAnchorCatalogEntry& find(ArtAnchor anchor) const;

    std::size_t size() const noexcept { return entries_.size(); }
    // Ascending (high, second) order.
    std::span<const BaseAnchorCatalogEntry> entries() const noexcept { return entries_; }

private:
    std::vector<BaseAnchorCatalogEntry> entries_;
};

}  // namespace chat

#endif  // CHAT_BASE_ANCHOR_CATALOG_HPP
