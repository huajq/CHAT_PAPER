#include "chat/node_allocator.hpp"

#include <bit>
#include <new>
#include <stdexcept>

#include <numa.h>
#include <unistd.h>

namespace chat {

void* NodeAllocator::allocateOwned(std::size_t size, std::size_t alignment) {
    const long pageSize = sysconf(_SC_PAGESIZE);
    if (size == 0 || pageSize <= 0 || !std::has_single_bit(alignment) ||
        alignment > static_cast<std::size_t>(pageSize)) {
        throw std::invalid_argument(
            "owned NUMA allocation requires non-zero size and page-compatible alignment");
    }
    void* result = numa_alloc_onnode(size, numaNode());
    if (result == nullptr) {
        throw std::bad_alloc();
    }
    return result;
}

void NodeAllocator::releaseOwned(void* address, std::size_t size,
                                 std::size_t alignment) noexcept {
    (void)alignment;
    if (address != nullptr && size != 0) {
        numa_free(address, size);
    }
}

}  // namespace chat
