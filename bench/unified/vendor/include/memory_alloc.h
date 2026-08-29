#ifndef MEMORY_ALLOC_H
#define MEMORY_ALLOC_H

#include <stdint.h>
#include <cassert>
#include <iostream>

// 内存池地址
//---- memtable -------
extern __thread char *mt_start_addr;
extern __thread char *mt_curr_addr;
//---- basetable -------
extern uint64_t BT_SPACE_PER_THREAD;
extern __thread char *bt_start_addr;
extern __thread char *bt_curr_addr;

inline void *mt_data_alloc(size_t size) {
    void *ret = mt_curr_addr;
    mt_curr_addr += size;
    return ret;
}

inline void *bt_data_alloc(size_t size) {
    void *ret = bt_curr_addr;
    bt_curr_addr += size;
    assert(bt_curr_addr <= bt_start_addr + BT_SPACE_PER_THREAD);
    return ret;
}

// 对齐地址计算
constexpr size_t ALIGNMENT = 128;
inline char* calculateAlignedAddress(char* baseAddr, size_t offset) {
    size_t rawAddr = reinterpret_cast<size_t>(baseAddr) + offset;
    size_t misalignment = rawAddr % ALIGNMENT;
    size_t adjustment = misalignment == 0 ? 0 : ALIGNMENT - misalignment;
    size_t alignedAddr = rawAddr + adjustment;
    return reinterpret_cast<char*>(alignedAddr);
}

#endif