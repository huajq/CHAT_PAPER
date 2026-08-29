#!/usr/bin/env bash
# 正式 paired 测量启动器（测量纪律见 AGENTS.md "测量纪律" 一节）。
# 用法: run_paired_formal.sh <driver-binary> <result-dir> [driver args...]
# 强制: 拒绝 tests-ON 产物; 自动落盘 binary.sha256 / build-macros.txt /
# worktree-diff.patch(.sha256)。
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 <driver-binary> <result-dir> [driver args...]" >&2
  exit 2
fi
BIN="$1"; OUT="$2"; shift 2
REPO="${CHAT_REPO:-$HOME/CHAT}"

[ -x "$BIN" ] || { echo "binary not executable: $BIN" >&2; exit 2; }
mkdir -p "$OUT"

# 1) tests-OFF 强制: 从二进制路径推断构建目录, 核对宏。
BUILD_DIR="$(dirname "$BIN")"
MACROS=""
if [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
  MACROS="$(grep -E "CHAT_BUILD_TESTS:BOOL|CHAT_RUNTIME_TESTING|CHAT_ARTPOOL_TESTING" \
            "$BUILD_DIR/CMakeCache.txt" || true)"
fi
if [ -f "$BUILD_DIR/CMakeFiles/chat_runtime.dir/flags.make" ]; then
  MACROS="$MACROS
$(grep -E "CHAT_RUNTIME_TESTING|CHAT_ARTPOOL_TESTING" \
  "$BUILD_DIR/CMakeFiles/chat_runtime.dir/flags.make" || true)"
fi
if echo "$MACROS" | grep -qE "CHAT_BUILD_TESTS:BOOL=ON|CHAT_RUNTIME_TESTING=1|CHAT_ARTPOOL_TESTING=1"; then
  echo "FATAL: tests-ON build detected via $BUILD_DIR macros; 正式出数必须 tests-OFF (见 AGENTS.md)" >&2
  echo "$MACROS" >&2
  exit 1
fi

# 2) 证据落盘。
sha256sum "$BIN" | awk "{print \$1}" > "$OUT/binary.sha256"
printf "%s\n" "$MACROS" > "$OUT/build-macros.txt"
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" diff --binary > "$OUT/worktree-diff.patch" || true
  [ -s "$OUT/worktree-diff.patch" ] && \
    sha256sum "$OUT/worktree-diff.patch" | awk "{print \$1}" > "$OUT/manifest.sha256" || true
fi

# 3) 启动被测驱动。
exec "$BIN" "$@"
