#!/usr/bin/env python3
"""Run report-only coroutine delegated-read experiments.

This intentionally does *not* feed the historical sync paired-workload gate.
That gate remains a direct-read/write regression control.  A delegated run
contains raw samples for current-direct, current-delegated,
current-auto-delegated, and the isolated CHAT_OLD Batch/process_batch path,
plus the required independent C++20/Boost runtime A/B samples.
"""
import argparse
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import tempfile
import time


def run(binary, arguments, output):
    command = [str(binary)] + [str(value) for pair in arguments.items()
                               for value in pair]
    started = time.monotonic()
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{binary.name} exited {result.returncode}:\n"
                           f"{result.stdout}{result.stderr}")
    rows = [json.loads(line) for line in output.read_text().splitlines() if line]
    if len(rows) != 1:
        raise RuntimeError(f"{binary.name} emitted {len(rows)} rows, expected one")
    rows[0]["runner_elapsed_seconds"] = time.monotonic() - started
    return rows[0]


def assert_old_base_arena(bytes_requested):
    # CHAT_OLD's Base allocator is a fixed per-CN-worker bump arena. Its
    # 128 x (1 + 256) N256 balanced skeleton needs 20,009,189,376 bytes over
    # the fixed 6 CN x 48 worker paper topology before even one corpus key is
    # inserted. Mirror the adapter's startup fail-closed guard here so a
    # malformed campaign never spends a full state-build only to crash.
    minimum = 20_009_189_376
    if bytes_requested < minimum:
        raise SystemExit(
            f"--base-table-bytes must be at least {minimum} for CHAT_OLD "
            "Base skeleton storage")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_metadata(binary, require_auto=False, require_old_coro=False,
                   require_production_runtime=False):
    """Return measured-binary metadata and fail closed on a test build.

    A delegated campaign is a formal throughput experiment, not a test-build
    smoke harness.  Checking the CMake cache and generated target definitions
    before the expensive corpus setup prevents accidental CHAT_RUNTIME_TESTING
    or ARTPOOL-testing diagnostics from contaminating the report.
    """
    binary = binary.resolve()
    if not binary.is_file() or not binary.stat().st_mode & 0o111:
        raise SystemExit(f"campaign binary is not executable: {binary}")
    build_dir = binary.parent
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        raise SystemExit(f"cannot locate CMakeCache.txt beside {binary}")
    cache_text = cache.read_text()
    runtime_flags = build_dir / "CMakeFiles/chat_runtime.dir/flags.make"
    artpool_flags = build_dir / "CMakeFiles/artpool_olc.dir/flags.make"
    flags = "\n".join(path.read_text() for path in (runtime_flags, artpool_flags)
                      if path.is_file())
    if ("CHAT_BUILD_TESTS:BOOL=ON" in cache_text or
            "CHAT_RUNTIME_TESTING=1" in flags or
            "CHAT_ARTPOOL_TESTING=1" in flags):
        raise SystemExit(
            f"{binary} is a tests-ON build; formal delegated campaign requires "
            "CHAT_BUILD_TESTS=OFF / CHAT_RUNTIME_TESTING=0")
    if "CMAKE_BUILD_TYPE:STRING=Release" not in cache_text:
        raise SystemExit(f"{binary} is not a Release build")
    if "CHAT_ENABLE_NATIVE_OPTIMIZATIONS:BOOL=ON" not in cache_text:
        raise SystemExit(
            f"{binary} is not a native-optimization build; formal delegated "
            "campaign requires CHAT_ENABLE_NATIVE_OPTIMIZATIONS=ON")
    if require_auto and "CHAT_COROUTINE_RUNTIME:STRING=auto" not in cache_text:
        raise SystemExit(
            "runtime A/B requires --current from a CHAT_COROUTINE_RUNTIME=auto build")
    if require_old_coro and "CHAT_BUILD_OLD_ARTPOOL_COMPARATOR:BOOL=ON" not in cache_text:
        raise SystemExit(
            "--old-coro must come from CHAT_BUILD_OLD_ARTPOOL_COMPARATOR=ON")
    runtime_match = re.search(
        r"^CHAT_COROUTINE_RUNTIME:STRING=(cpp20|boost|auto)$",
        cache_text, re.MULTILINE)
    if runtime_match is None:
        raise SystemExit(f"cannot identify coroutine runtime for {binary}")
    runtime = runtime_match.group(1)
    if require_production_runtime and runtime == "auto":
        raise SystemExit(
            "--current-production must link exactly one coroutine runtime")
    macro_lines = [line for line in (cache_text + "\n" + flags).splitlines()
                   if re.search(r"CHAT_(BUILD_TESTS|RUNTIME_TESTING|ARTPOOL_TESTING|"
                                r"COROUTINE_RUNTIME)", line)]
    return {
        "path": str(binary),
        "sha256": sha256_file(binary),
        "build_dir": str(build_dir.resolve()),
        "build_macros": macro_lines,
        "coroutine_runtime": runtime,
    }


def _worktree_patch(repository):
    result = subprocess.run(["git", "-C", str(repository), "diff", "--binary"],
                            text=True, capture_output=True)
    if result.returncode:
        raise SystemExit(f"cannot collect worktree diff from {repository}: {result.stderr}")
    untracked = subprocess.run(
        ["git", "-C", str(repository), "ls-files", "--others", "--exclude-standard"],
        text=True, capture_output=True)
    if untracked.returncode:
        raise SystemExit(f"cannot list untracked files from {repository}: {untracked.stderr}")
    patch_text = result.stdout
    for relative in filter(None, untracked.stdout.splitlines()):
        path = pathlib.PurePath(relative)
        # Python bytecode is a local interpreter cache, never measured
        # source. Excluding it keeps the evidence manifest deterministic
        # without deleting any user file from the worktree.
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        addition = subprocess.run(
            ["git", "-C", str(repository), "diff", "--binary", "--no-index",
             "/dev/null", str(repository / relative)],
            text=True, capture_output=True)
        if addition.returncode not in (0, 1):
            raise SystemExit(f"cannot capture untracked file {relative}: {addition.stderr}")
        patch_text += addition.stdout
    return patch_text


def write_formal_evidence(directory, repository, old_repository,
                          current_ab, current_production, old_coro):
    """Persist AGENTS.md-required evidence without mixing it into timing."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "binary.sha256").write_text(
        f"{current_ab['sha256']}  {current_ab['path']}\n"
        f"{current_production['sha256']}  {current_production['path']}\n"
        f"{old_coro['sha256']}  {old_coro['path']}\n")
    (directory / "build-macros.txt").write_text(
        "[current-ab]\n" + "\n".join(current_ab["build_macros"]) +
        "\n[current-production]\n" +
        "\n".join(current_production["build_macros"]) +
        "\n[old-coro]\n" + "\n".join(old_coro["build_macros"]) + "\n")
    patch_text = _worktree_patch(repository)
    patch = directory / "worktree-diff.patch"
    patch.write_text(patch_text)
    (directory / "worktree-diff.patch.sha256").write_text(
        sha256_file(patch) + "\n")
    old_patch = directory / "chat-old-worktree-diff.patch"
    old_patch.write_text(_worktree_patch(old_repository))
    (directory / "chat-old-worktree-diff.patch.sha256").write_text(
        sha256_file(old_patch) + "\n")
    return {
        "directory": str(directory.resolve()),
        "binary_sha256": "binary.sha256",
        "build_macros": "build-macros.txt",
        "worktree_diff": "worktree-diff.patch",
        "worktree_diff_sha256": "worktree-diff.patch.sha256",
        "worktree_diff_sha256_value": sha256_file(patch),
        "old_worktree_diff": "chat-old-worktree-diff.patch",
        "old_worktree_diff_sha256": "chat-old-worktree-diff.patch.sha256",
        "old_worktree_diff_sha256_value": sha256_file(old_patch),
    }


def summary(rows):
    samples = [row["throughput_mops"] for row in rows]
    return {
        "raw_samples_mops": samples,
        "median_mops": statistics.median(samples),
        "min_mops": min(samples),
        "max_mops": max(samples),
        "cv_pct": (statistics.stdev(samples) / statistics.mean(samples) * 100.0
                   if len(samples) > 1 else 0.0),
    }


def read_state_shapes(rows):
    return sorted({(row["read_state_base_records"],
                    row["read_state_frozen_records"],
                    row["read_state_active_records"])
                   for row in rows})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-ab", type=pathlib.Path, required=True,
                        help="tests-OFF native auto-runtime binary used only for A/B")
    parser.add_argument("--current-production", type=pathlib.Path, required=True,
                        help="tests-OFF native winner-only binary for final modes")
    parser.add_argument("--old-coro", type=pathlib.Path, required=True)
    parser.add_argument("--load-input", type=pathlib.Path, required=True)
    parser.add_argument("--read-input", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--formal-evidence-dir", type=pathlib.Path, required=True,
                        help="Write tests-OFF binary, macro, and worktree evidence here")
    parser.add_argument("--source-repo", type=pathlib.Path,
                        default=pathlib.Path(__file__).resolve().parent.parent,
                        help="CHAT worktree whose diff is captured with --formal-evidence-dir")
    parser.add_argument("--old-source-repo", type=pathlib.Path,
                        default=pathlib.Path(__file__).resolve().parent.parent.parent / "CHAT_OLD",
                        help="CHAT_OLD worktree captured with --formal-evidence-dir")
    parser.add_argument("--source-snapshot-current", required=True)
    parser.add_argument("--source-snapshot-old", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--arena-bytes", type=int, default=32 << 30)
    parser.add_argument("--prebuild-bytes", type=int, default=256 << 20)
    parser.add_argument("--ring-capacity", type=int, default=1024)
    parser.add_argument("--base-worker-arena-bytes", type=int, default=128 << 20)
    parser.add_argument("--base-table-bytes", type=int, default=48 << 30)
    parser.add_argument("--phys-cpus", default="0-47,192-239")
    parser.add_argument("--cn-cpus", default="48-191,240-383")
    args = parser.parse_args()
    if args.rounds != 3:
        raise SystemExit("delegated campaign requires exactly three alternating rounds")
    assert_old_base_arena(args.base_table_bytes)
    current_ab_binary = build_metadata(args.current_ab, require_auto=True)
    current_production_binary = build_metadata(
        args.current_production, require_production_runtime=True)
    old_coro_binary = build_metadata(args.old_coro, require_old_coro=True)
    evidence = write_formal_evidence(args.formal_evidence_dir,
                                      args.source_repo.resolve(),
                                      args.old_source_repo.resolve(),
                                      current_ab_binary,
                                      current_production_binary,
                                      old_coro_binary)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    modes = {"current-direct": [], "current-delegated": [],
             "current-auto-delegated": [], "old-coro": []}
    runtime_samples = {"cpp20": [], "boost": []}
    with tempfile.TemporaryDirectory(prefix="chat-delegated-read-") as directory:
        directory = pathlib.Path(directory)

        def current_args(path, runtime=None):
            values = {
                "--phase": "read", "--load-input": args.load_input,
                "--read-input": args.read_input, "--output": path,
                "--rounds": 1, "--warmup": 0, "--phys-cpus": args.phys_cpus,
                "--cn-cpus": args.cn_cpus,
                "--source-snapshot-id": args.source_snapshot_current,
                "--source-manifest-sha256": evidence["worktree_diff_sha256_value"],
                "--interference-state": "clear", "--retry-index": 0,
                "--arena-bytes": args.arena_bytes,
                "--prebuild-bytes": args.prebuild_bytes,
                "--ring-capacity": args.ring_capacity,
                "--base-worker-arena-bytes": args.base_worker_arena_bytes,
            }
            if runtime:
                values["--coroutine-runtime"] = runtime
            return values

        def old_args(path):
            return {
                "--phase": "read", "--load-input": args.load_input,
                "--read-input": args.read_input, "--output": path,
                "--rounds": 1, "--warmup": 0, "--phys-cpus": args.phys_cpus,
                "--cn-cpus": args.cn_cpus,
                "--source-snapshot-id": args.source_snapshot_old,
                "--source-manifest-sha256": evidence["old_worktree_diff_sha256_value"],
                "--interference-state": "clear", "--retry-index": 0,
                "--base-table-bytes": args.base_table_bytes,
            }

        # Independent alternating adapter A/B.  `--current` must be built
        # with CHAT_COROUTINE_RUNTIME=auto; an explicit production build fails
        # closed if asked for an adapter it did not link.
        for round_index in range(args.rounds):
            for runtime in ("cpp20", "boost") if round_index % 2 == 0 else ("boost", "cpp20"):
                out = directory / f"runtime-{round_index}-{runtime}.jsonl"
                command = current_args(out, runtime)
                command.update({"--read-path": "delegated",
                                "--delegated-coroutines": 3,
                                "--delegated-batch-capacity": 32})
                row = run(args.current_ab, command, out)
                row["campaign_round"] = round_index
                runtime_samples[runtime].append(row)

        cpp20 = summary(runtime_samples["cpp20"])["median_mops"]
        boost = summary(runtime_samples["boost"])["median_mops"]
        winner = "cpp20" if abs(cpp20 - boost) / max(cpp20, boost) < 0.03 \
            else ("cpp20" if cpp20 > boost else "boost")
        if current_production_binary["coroutine_runtime"] != winner:
            raise SystemExit(
                "--current-production runtime does not match the A/B winner: "
                f"expected {winner}, got "
                f"{current_production_binary['coroutine_runtime']}")

        # The paper comparison runs interleave the direct control, new modes,
        # and old protocol.  No value is an adoption threshold.
        order = ("current-direct", "old-coro", "current-auto-delegated",
                 "current-delegated")
        for round_index in range(args.rounds):
            for name in order if round_index % 2 == 0 else tuple(reversed(order)):
                out = directory / f"{name}-{round_index}.jsonl"
                if name == "old-coro":
                    command = old_args(out)
                    command["--read-path"] = "coro"
                    row = run(args.old_coro, command, out)
                else:
                    command = current_args(out, winner if name != "current-direct" else None)
                    if name == "current-direct":
                        # The direct control uses the current synchronous
                        # seam, but must share the delegated paper cell's 96
                        # WN workload cores rather than the legacy sync16
                        # paired-workload reader topology.
                        command["--read-path"] = "direct"
                        command["--read-worker-topology"] = "paper96"
                    else:
                        command.update({"--read-path": "auto" if name.endswith("auto-delegated")
                                                        else "delegated",
                                        "--delegated-coroutines": 3,
                                        "--delegated-batch-capacity": 32})
                    row = run(args.current_production, command, out)
                row["campaign_round"] = round_index
                modes[name].append(row)

    campaign = {
        "schema": "delegated-read-campaign/1",
        "report_only": True,
        "paper_topology": {"wn_nodes": 2, "cn_nodes": 6,
                           "wn_workers": 96, "cn_consumers": 288,
                           "coroutines_per_worker": 3, "batch_capacity": 32,
                           "cn_read_quota": 8},
        "runtime_ab": {"samples": runtime_samples,
                       "cpp20": summary(runtime_samples["cpp20"]),
                       "boost": summary(runtime_samples["boost"]),
                       "winner": winner,
                       "tie_rule": "within 3 percent selects cpp20"},
        "binaries": {"current_ab": current_ab_binary,
                     "current_production": current_production_binary,
                     "old_coro": old_coro_binary},
        "modes": {name: {"rows": rows, **summary(rows)}
                  for name, rows in modes.items()},
    }
    current_shapes = sorted({shape for name in (
        "current-direct", "current-delegated", "current-auto-delegated")
        for shape in read_state_shapes(modes[name])})
    old_shapes = read_state_shapes(modes["old-coro"])
    campaign["read_state"] = {
        "current_observed_shapes": current_shapes,
        "old_observed_shapes": old_shapes,
        "layer_parity": current_shapes == old_shapes,
        "shape_order": ["base", "frozen", "active"],
    }
    campaign["formal_evidence"] = evidence
    args.output.write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps(campaign, indent=2))


if __name__ == "__main__":
    main()
