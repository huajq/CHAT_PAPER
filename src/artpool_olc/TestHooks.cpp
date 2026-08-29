#include "artpool_olc/TestHooks.h"

#ifdef CHAT_ARTPOOL_TESTING
namespace ARTPOOL_OLC::testing {
HookGate hookGates[static_cast<int>(HookPoint::kCount)];

thread_local LookupStopTrace lookupStopTrace;
thread_local int recheckDepth = 0;
std::atomic<std::uint64_t> nfTotal[4] = {};
std::atomic<std::uint64_t> edgeGuardFires{0};
std::atomic<std::uint64_t> nfRefound[4] = {};

namespace {
struct NfDump {
    ~NfDump() {
        std::fprintf(stderr,
            "[NF] nomatch=%llu/%llu exhausted=%llu/%llu nullslot=%llu/%llu leafmm=%llu/%llu\n",
            (unsigned long long)nfRefound[0].load(), (unsigned long long)nfTotal[0].load(),
            (unsigned long long)nfRefound[1].load(), (unsigned long long)nfTotal[1].load(),
            (unsigned long long)nfRefound[2].load(), (unsigned long long)nfTotal[2].load(),
            (unsigned long long)nfRefound[3].load(), (unsigned long long)nfTotal[3].load());
    }
};
NfDump nfDumpInstance;
}

std::atomic<std::uint32_t> keyWriteSeq{0};
KeyWriteEvent keyWriteRing[128];
std::atomic<std::uint32_t> linkWriteSeq{0};
KeyWriteEvent linkWriteRing[256];
}
#endif
