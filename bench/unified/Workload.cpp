#include "Workload.h"

#include <numa.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <new>
#include <stdexcept>
#include <utility>

namespace unified_bench {
namespace {

class MappedFile {
public:
    explicit MappedFile(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("cannot open workload file: " + path);
        }
        struct stat st;
        if (::fstat(fd_, &st) != 0 || st.st_size < 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("cannot stat workload file: " + path);
        }
        size_ = static_cast<std::size_t>(st.st_size);
        if (size_ == 0) {
            return;
        }
        void* mapped = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("cannot mmap workload file: " + path);
        }
        ::madvise(mapped, size_, MADV_SEQUENTIAL);
        data_ = static_cast<const char*>(mapped);
    }
    ~MappedFile() {
        if (data_ != nullptr) {
            ::munmap(const_cast<char*>(data_), size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const char* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    const char* data_ = nullptr;
    std::size_t size_ = 0;
    int fd_ = -1;
};

bool isSpace(char c) {
    return c == 0x20 || c == 0x09 || c == 0x0a || c == 0x0d;
}

std::uint64_t parseOps(const char* data, std::size_t size, Op* out,
                       std::uint64_t maxOps, const std::string& path,
                       bool* allRead = nullptr) {
    std::uint64_t count = 0;
    const char* p = data;
    const char* const end = data + size;
    while (p < end && count < maxOps) {
        while (p < end && isSpace(*p)) ++p;
        if (p >= end) break;
        OpKind kind;
        const char c = *p;
        if (c == 0x49) {        // I
            kind = OpKind::Insert;
        } else if (c == 0x52) { // R
            kind = OpKind::Read;
        } else if (c == 0x55) { // U
            kind = OpKind::Update;
        } else if (c == 0x53) { // S
            kind = OpKind::Scan;
        } else {
            throw std::runtime_error("unrecognized opcode in " + path);
        }
        if (allRead != nullptr && kind != OpKind::Read) *allRead = false;
        while (p < end && !isSpace(*p)) ++p;
        while (p < end && (*p == 0x20 || *p == 0x09)) ++p;
        std::uint64_t key = 0;
        bool anyDigit = false;
        while (p < end && *p >= 0x30 && *p <= 0x39) {
            key = key * 10 + static_cast<std::uint64_t>(*p - 0x30);
            anyDigit = true;
            ++p;
        }
        if (!anyDigit) {
            throw std::runtime_error("missing key in " + path);
        }
        if (key == 0 || key >= (std::uint64_t{1} << 63)) {
            throw std::runtime_error("workload key outside [1, 2^63) in " + path);
        }
        std::uint16_t scanLen = 0;
        if (kind == OpKind::Scan) {
            while (p < end && (*p == 0x20 || *p == 0x09)) ++p;
            std::uint64_t len = 0;
            bool anyLenDigit = false;
            while (p < end && *p >= 0x30 && *p <= 0x39) {
                len = len * 10 + static_cast<std::uint64_t>(*p - 0x30);
                anyLenDigit = true;
                ++p;
            }
            if (!anyLenDigit) {
                throw std::runtime_error("missing scan length in " + path);
            }
            if (len == 0 || len > 1024) {
                throw std::runtime_error("scan length outside [1, 1024] in " + path);
            }
            scanLen = static_cast<std::uint16_t>(len);
        }
        // The op buffers are raw NUMA memory: every field is set explicitly.
        out[count].key = key;
        out[count].kind = kind;
        out[count].scanLen = scanLen;
        ++count;
    }
    return count;
}

// YCSB E shape: rewrite every txn Read into a Scan whose page length is
// uniform in [1, 100], chosen deterministically from the op index so runs
// are reproducible. The zipf start-key distribution of the txn span is
// preserved; Insert/Update ops are left untouched.
void convertTxnsToScans(Op* ops, std::uint64_t count) {
    for (std::uint64_t i = 0; i < count; ++i) {
        if (ops[i].kind != OpKind::Read) continue;
        std::uint64_t h = i + 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
        h = h ^ (h >> 31);
        ops[i].kind = OpKind::Scan;
        ops[i].scanLen = static_cast<std::uint16_t>(1 + (h % 100));
    }
}

Op* allocOps(std::uint64_t count, int numaNode) {
    if (count == 0) return nullptr;
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(Op);
    if (numa_available() < 0) {
        return static_cast<Op*>(::operator new(bytes));
    }
    void* p = ::numa_alloc_onnode(bytes, numaNode);
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return static_cast<Op*>(p);
}

void freeOps(Op* p, std::uint64_t count) {
    if (p == nullptr) return;
    if (numa_available() < 0) {
        ::operator delete(p);
        return;
    }
    ::numa_free(p, static_cast<std::size_t>(count) * sizeof(Op));
}

std::string deriveTxnPath(const std::string& loadPath) {
    const std::size_t slash = loadPath.find_last_of(0x2F);
    const std::size_t base = (slash == std::string::npos) ? 0 : slash + 1;
    const std::string name = loadPath.substr(base);
    if (name.rfind("load", 0) != 0) {
        return {};
    }
    const std::string derived =
        loadPath.substr(0, base) + "txns" + name.substr(4);
    struct stat st;
    if (::stat(derived.c_str(), &st) != 0) {
        return {};
    }
    return derived;
}

}  // namespace

Workload::Workload(Workload&& other) noexcept {
    *this = std::move(other);
}

Workload& Workload::operator=(Workload&& other) noexcept {
    if (this != &other) {
        freeOps(loadOps_, loadCapacity_);
        freeOps(txnOps_, txnCapacity_);
        loadOps_ = other.loadOps_;
        txnOps_ = other.txnOps_;
        loadCapacity_ = other.loadCapacity_;
        txnCapacity_ = other.txnCapacity_;
        warmupSize_ = other.warmupSize_;
        insertSize_ = other.insertSize_;
        txnSize_ = other.txnSize_;
        txnPureRead_ = other.txnPureRead_;
        workloadName_ = std::move(other.workloadName_);
        loadPath_ = std::move(other.loadPath_);
        txnPath_ = std::move(other.txnPath_);
        other.loadOps_ = nullptr;
        other.txnOps_ = nullptr;
        other.loadCapacity_ = 0;
        other.txnCapacity_ = 0;
        other.warmupSize_ = 0;
        other.insertSize_ = 0;
        other.txnSize_ = 0;
    }
    return *this;
}

Workload::~Workload() {
    freeOps(loadOps_, loadCapacity_);
    freeOps(txnOps_, txnCapacity_);
}

Workload Workload::load(const std::string& datPath, const WorkloadConfig& cfg) {
    Workload wl;
    wl.loadPath_ = datPath;
    const std::size_t slash = datPath.find_last_of(0x2F);
    const std::size_t base = (slash == std::string::npos) ? 0 : slash + 1;
    std::string name = datPath.substr(base);
    const std::size_t dot = name.find_last_of(0x2E);
    if (dot != std::string::npos) {
        name = name.substr(0, dot);
    }
    wl.workloadName_ = name;

    MappedFile primary(datPath);
    const char* p = primary.data();
    const char* const end = p + primary.size();
    while (p < end && isSpace(*p)) ++p;
    const bool insertStream = (p < end && *p == 0x49);

    if (insertStream) {
        const std::uint64_t wanted = cfg.warmupOps + cfg.insertOps;
        wl.loadOps_ = allocOps(wanted, cfg.numaNode);
        wl.loadCapacity_ = wanted;
        const std::uint64_t got =
            parseOps(primary.data(), primary.size(), wl.loadOps_, wanted, datPath);
        wl.warmupSize_ = (got < cfg.warmupOps) ? got : cfg.warmupOps;
        wl.insertSize_ = got - wl.warmupSize_;
        wl.txnPath_ = deriveTxnPath(datPath);
        if (!wl.txnPath_.empty() && cfg.txnOps > 0) {
            MappedFile txnFile(wl.txnPath_);
            wl.txnOps_ = allocOps(cfg.txnOps, cfg.numaNode);
            wl.txnCapacity_ = cfg.txnOps;
            wl.txnSize_ = parseOps(txnFile.data(), txnFile.size(), wl.txnOps_,
                                   cfg.txnOps, wl.txnPath_, &wl.txnPureRead_);
            if (cfg.scanTxns) {
                convertTxnsToScans(wl.txnOps_, wl.txnSize_);
                wl.txnPureRead_ = false;
            }
        }
    } else {
        wl.txnPath_ = datPath;
        if (cfg.txnOps > 0) {
            wl.txnOps_ = allocOps(cfg.txnOps, cfg.numaNode);
            wl.txnCapacity_ = cfg.txnOps;
            wl.txnSize_ = parseOps(primary.data(), primary.size(), wl.txnOps_,
                                   cfg.txnOps, datPath, &wl.txnPureRead_);
            if (cfg.scanTxns) {
                convertTxnsToScans(wl.txnOps_, wl.txnSize_);
                wl.txnPureRead_ = false;
            }
        }
    }
    return wl;
}

}  // namespace unified_bench
