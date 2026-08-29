# index-microbench subset for CHAT_PAPER

This directory retains only the components used by the unified benchmark:
`BTreeOLC/` and `masstree/`. The upstream benchmark drivers, PCM, BwTree,
skiplist variants, duplicate ARTOLC sources, and workload bundles are not
part of the paper distribution.

Build the Masstree interface before the first CMake build:

```sh
make -C bench/unified/vendor/index-microbench/masstree mtIndexAPI.a
```
