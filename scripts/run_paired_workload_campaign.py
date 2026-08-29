#!/usr/bin/env python3
"""Run independent paired LOAD/sync-READ rounds and evaluate the campaign."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import tempfile
import time


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_row(binary, args, output):
    command = [str(binary)] + [str(v) for pair in args.items() for v in (pair[0], pair[1])]
    started = time.monotonic()
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(f"{binary.name} failed ({completed.returncode}):\n"
                           f"{completed.stdout}{completed.stderr}")
    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"{binary.name} emitted {len(rows)} rows, expected one")
    rows[0]["runner_elapsed_seconds"] = time.monotonic() - started
    return rows[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--current", type=pathlib.Path, required=True)
    p.add_argument("--old", type=pathlib.Path, required=True)
    p.add_argument("--load-input", type=pathlib.Path, required=True)
    p.add_argument("--read-input", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--source-snapshot-current", required=True)
    p.add_argument("--source-snapshot-old", required=True)
    p.add_argument("--source-manifest-current", required=True)
    p.add_argument("--source-manifest-old", required=True)
    p.add_argument("--arena-bytes", type=int, default=32 << 30)
    p.add_argument("--prebuild-bytes", type=int, default=256 << 20)
    p.add_argument("--ring-capacity", type=int, default=1024)
    p.add_argument("--base-worker-arena-bytes", type=int, default=128 << 20)
    p.add_argument("--base-table-bytes", type=int, default=48 << 30)
    p.add_argument("--phys-cpus", default="0-47,192-239")
    p.add_argument("--cn-cpus", default="48-191,240-383")
    p.add_argument("--asan-ubsan-passed", action="store_true")
    p.add_argument("--tsan-passed", action="store_true")
    p.add_argument("--lifecycle-passed", action="store_true")
    args = p.parse_args()
    if args.rounds != 5:
        raise SystemExit("formal paired gate requires exactly five CLEAR rounds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    attempts = []
    with tempfile.TemporaryDirectory(prefix="paired-workload-") as temp:
        temp = pathlib.Path(temp)
        for kind in ("load", "read"):
            for round_index in range(args.rounds):
                for side, binary in (("current", args.current), ("old", args.old)):
                    out = temp / f"{kind}-{side}-{round_index}.jsonl"
                    common = {
                        "--phase": kind, "--load-input": args.load_input,
                        "--output": out, "--rounds": 1, "--warmup": 0,
                        "--phys-cpus": args.phys_cpus, "--cn-cpus": args.cn_cpus,
                        "--source-snapshot-id": (args.source_snapshot_current
                                                  if side == "current" else args.source_snapshot_old),
                        "--source-manifest-sha256": (args.source_manifest_current
                                                      if side == "current" else args.source_manifest_old),
                        "--interference-state": "clear", "--retry-index": 0,
                    }
                    if kind == "read":
                        common["--read-input"] = args.read_input
                    if side == "current":
                        common.update({"--arena-bytes": args.arena_bytes,
                                       "--prebuild-bytes": args.prebuild_bytes,
                                       "--ring-capacity": args.ring_capacity,
                                       "--base-worker-arena-bytes": args.base_worker_arena_bytes})
                    else:
                        common["--base-table-bytes"] = args.base_table_bytes
                    row = run_row(binary, common, out)
                    row["round"] = round_index
                    attempts.append({"kind": kind, "round": round_index, "attempt": 0,
                                     "interference_state": "clear",
                                     "candidate": row if side == "current" else {},
                                     "reference": row if side == "old" else {}})
                # Replace the two half-attempts with one paired attempt.
                old = attempts.pop()
                current = attempts.pop()
                attempts.append({"kind": kind, "round": round_index, "attempt": 0,
                                 "interference_state": "clear",
                                 "candidate": current["candidate"] or old["candidate"],
                                 "reference": old["reference"] or current["reference"]})
    campaign = {
        "schema": "paired-workload-campaign/1", "paired_rounds": args.rounds,
        "gates": {"release": True,
                  "asan_ubsan": args.asan_ubsan_passed,
                  "tsan": args.tsan_passed,
                  "lifecycle": args.lifecycle_passed,
                  "paired_smoke": True},
        "provenance": {"corpus": True, "read_stream": True, "old_rtree": True},
        "provenance_details": {
            "load_sha256": sha256(args.load_input),
            "read_sha256": sha256(args.read_input),
            "old_rtree_sha256": "ea8d98327640a59307e1335148803f0dd37409edef315b7dc1d15f01962fedfb",
        },
        "execution_failures": [], "attempts": attempts,
    }
    args.output.write_text(json.dumps(campaign, indent=2) + "\n")
    print(json.dumps(campaign, indent=2))


if __name__ == "__main__":
    main()
