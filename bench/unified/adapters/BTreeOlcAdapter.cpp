#include "BTreeOlcAdapter.h"

#include "BTreeOLC/BTreeOLC_child_layout.h"

#include <limits>
#include <vector>

namespace unified_bench {

namespace {
using Tree = btreeolc::BTree<std::uint64_t, std::uint64_t>;
Tree* treeOf(void* p) { return static_cast<Tree*>(p); }
}  // namespace

BTreeOlcAdapter::BTreeOlcAdapter() : tree_(new Tree()) {}

BTreeOlcAdapter::~BTreeOlcAdapter() {
    delete treeOf(tree_);
}

bool BTreeOlcAdapter::insert(std::uint64_t key, std::uint64_t value,
                             ThreadCtx&) {
    treeOf(tree_)->insert(key, value);
    return true;
}

bool BTreeOlcAdapter::read(std::uint64_t key, std::uint64_t& valueOut,
                           ThreadCtx&) {
    return treeOf(tree_)->lookup(key, valueOut);
}

bool BTreeOlcAdapter::upsert(std::uint64_t key, std::uint64_t value,
                             ThreadCtx& ctx) {
    return insert(key, value, ctx);
}

std::uint64_t BTreeOlcAdapter::scan(std::uint64_t lowKey, int count,
                                    std::uint64_t* out, ThreadCtx&) {
    if (count <= 0 || out == nullptr) return 0;
    std::uint64_t total = 0;
    std::uint64_t nextKey = lowKey;
    while (total < static_cast<std::uint64_t>(count)) {
        const std::uint64_t n = treeOf(tree_)->scan(
            nextKey, count - static_cast<int>(total), out + total);
        if (n == 0) break;
        total += n;
        if (total == static_cast<std::uint64_t>(count)) break;
        const std::uint64_t last = out[total - 1];
        if (last == std::numeric_limits<std::uint64_t>::max()) break;
        nextKey = last + 1;
    }
    return total;
}

std::uint64_t BTreeOlcAdapter::memoryFootprint() const {
    using Node = btreeolc::NodeBase;
    std::vector<const Node*> stack{treeOf(tree_)->root.load()};
    std::uint64_t total = 0;
    while (!stack.empty()) {
        const Node* node = stack.back();
        stack.pop_back();
        if (node == nullptr) continue;
        if (node->type == btreeolc::PageType::BTreeInner) {
            const auto* inner = static_cast<const btreeolc::BTreeInner<std::uint64_t>*>(node);
            total += sizeof(*inner);
            for (std::uint32_t i = 0; i <= inner->count; ++i) {
                stack.push_back(inner->children[i]);
            }
        } else {
            total += sizeof(btreeolc::BTreeLeaf<std::uint64_t, std::uint64_t>);
        }
    }
    return total;
}

}  // namespace unified_bench
