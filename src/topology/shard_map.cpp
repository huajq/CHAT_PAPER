#include "chat/topology.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace chat {

ShardMap::ShardMap(std::vector<ShardPlacement> placements)
    : placements_(std::move(placements)) {
    const std::size_t count = placements_.size();
    if (count == 0 || count > 128) {
        throw std::invalid_argument("ShardMap requires a shard count in [1, 128]");
    }

    std::sort(placements_.begin(), placements_.end(),
              [](const ShardPlacement& left, const ShardPlacement& right) {
                  return left.shard < right.shard;
              });
    std::set<int> baseNumaNodes;
    std::set<CooperativeNodeId> cooperativeNodes;
    std::vector<std::uint64_t> cumulativeThreadCounts;
    cumulativeThreadCounts.reserve(placements_.size());
    for (std::size_t index = 0; index < placements_.size(); ++index) {
        const ShardPlacement& item = placements_[index];
        if (item.shard.value() != index) {
            throw std::invalid_argument(
                "ShardMap shard identifiers must be unique and contiguous from zero");
        }
        if (item.workerNumaNode < 0 || item.baseNumaNode < 0) {
            throw std::invalid_argument("ShardMap NUMA node identifiers must be non-negative");
        }
        if (!baseNumaNodes.insert(item.baseNumaNode).second) {
            throw std::invalid_argument(
                "ShardMap requires exactly one Base shard per CN NUMA node");
        }
        if (!cooperativeNodes.insert(item.cooperativeNode).second) {
            throw std::invalid_argument(
                "ShardMap requires exactly one Base shard per CooperativeNode");
        }
        if (item.cooperativeThreadCount == 0 ||
            totalCooperativeThreadCount_ >
                std::numeric_limits<std::uint64_t>::max() -
                    item.cooperativeThreadCount) {
            throw std::invalid_argument(
                "ShardMap cooperative thread counts must be non-zero and summable");
        }
        totalCooperativeThreadCount_ += item.cooperativeThreadCount;
        cumulativeThreadCounts.push_back(totalCooperativeThreadCount_);
    }

    std::vector<bool> routed(count, false);
    for (std::uint64_t highByte = 0; highByte < 128; ++highByte) {
        const std::uint64_t weightedSlot =
            highByte * totalCooperativeThreadCount_ / 128;
        const auto it = std::upper_bound(cumulativeThreadCounts.begin(),
                                         cumulativeThreadCounts.end(),
                                         weightedSlot);
        const std::size_t shardIndex = static_cast<std::size_t>(
            std::distance(cumulativeThreadCounts.begin(), it));
        highByteToShard_[highByte] = static_cast<std::uint8_t>(shardIndex);
        routed[shardIndex] = true;
    }
    if (std::find(routed.begin(), routed.end(), false) != routed.end()) {
        throw std::invalid_argument(
            "ShardMap CN thread weights leave a Base shard with no key band");
    }
}

const ShardPlacement& ShardMap::placement(ShardId shard) const {
    const std::size_t index = shard.value();
    if (index >= placements_.size()) {
        throw std::out_of_range("ShardId is outside this ShardMap");
    }
    return placements_[index];
}

WorkingNodeId ShardMap::workingNodeFor(ShardId shard) const {
    return placement(shard).workingNode;
}

CooperativeNodeId ShardMap::cooperativeNodeFor(ShardId shard) const {
    return placement(shard).cooperativeNode;
}

ShardMap makePaperServerShardMap() {
    constexpr std::array<int, 2> kWorkingNumaNodes{0, 4};
    constexpr std::array<int, 6> kCooperativeNumaNodes{1, 2, 3, 5, 6, 7};
    constexpr std::uint32_t kThreadsPerCooperativeNuma = 48;
    constexpr std::size_t kShardCount = kCooperativeNumaNodes.size();

    std::vector<ShardPlacement> placements;
    placements.reserve(kShardCount);
    for (std::size_t shard = 0; shard < kShardCount; ++shard) {
        const std::size_t workingIndex = shard * kWorkingNumaNodes.size() / kShardCount;
        const std::size_t cooperativeIndex =
            shard * kCooperativeNumaNodes.size() / kShardCount;
        placements.push_back({
            ShardId(static_cast<std::uint16_t>(shard)),
            WorkingNodeId(static_cast<std::uint16_t>(workingIndex)),
            CooperativeNodeId(static_cast<std::uint16_t>(cooperativeIndex)),
            EndpointId(static_cast<std::uint16_t>(cooperativeIndex)),
            kWorkingNumaNodes[workingIndex],
            kCooperativeNumaNodes[cooperativeIndex],
            kThreadsPerCooperativeNuma,
        });
    }
    return ShardMap(std::move(placements));
}

}  // namespace chat
