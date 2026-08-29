#ifndef CHAT_TOPOLOGY_HPP
#define CHAT_TOPOLOGY_HPP

#include <cassert>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace chat {

template <typename Tag>
class StrongId {
public:
    constexpr StrongId() noexcept = default;
    explicit constexpr StrongId(std::uint16_t value) noexcept : value_(value) {}

    constexpr std::uint16_t value() const noexcept { return value_; }

    friend constexpr bool operator==(StrongId, StrongId) noexcept = default;
    friend constexpr auto operator<=>(StrongId, StrongId) noexcept = default;

private:
    std::uint16_t value_ = 0;
};

struct ShardIdTag;
struct WorkingNodeIdTag;
struct CooperativeNodeIdTag;
struct EndpointIdTag;

using ShardId = StrongId<ShardIdTag>;
using WorkingNodeId = StrongId<WorkingNodeIdTag>;
using CooperativeNodeId = StrongId<CooperativeNodeIdTag>;
using EndpointId = StrongId<EndpointIdTag>;

struct ShardPlacement {
    ShardId shard;
    WorkingNodeId workingNode;
    CooperativeNodeId cooperativeNode;
    EndpointId endpoint;
    int workerNumaNode = -1;
    int baseNumaNode = -1;
    // Number of CN execution threads on this Base shard's NUMA node. The
    // key-space share of the shard is proportional to this weight; the same
    // value sizes the CN transport/worker topology. A value of one preserves
    // the equal-width behavior of small synthetic maps.
    std::uint32_t cooperativeThreadCount = 1;
};

class ShardMap {
public:
    explicit ShardMap(std::vector<ShardPlacement> placements);

    // Task 7A supports non-negative int64 keys. Callers validate that contract
    // at their input boundary so routing remains branch-free and noexcept.
    const ShardPlacement& route(std::uint64_t nonnegativeKey) const noexcept {
        assert(nonnegativeKey <= static_cast<std::uint64_t>(INT64_MAX));
        const std::size_t highByte = static_cast<std::size_t>(nonnegativeKey >> 56);
        return placements_[highByteToShard_[highByte]];
    }

    const ShardPlacement& placement(ShardId shard) const;
    WorkingNodeId workingNodeFor(ShardId shard) const;
    CooperativeNodeId cooperativeNodeFor(ShardId shard) const;
    std::size_t shardCount() const noexcept { return placements_.size(); }

private:
    std::vector<ShardPlacement> placements_;
    std::array<std::uint8_t, 128> highByteToShard_{};
    std::uint64_t totalCooperativeThreadCount_ = 0;
};

ShardMap makePaperServerShardMap();

}  // namespace chat

#endif  // CHAT_TOPOLOGY_HPP
