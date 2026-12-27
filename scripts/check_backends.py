#!/usr/bin/env python3
"""Backend adaptation / device-compatibility check (M4).

Reads an op coverage config (JSON: list of {op, backends, cuda_device_resident,
device_allowed}) and prints:
  - operator coverage report per backend set (cpu, cuda, device)
  - uncovered ops per backend
  - device adapter status for endpoint platforms (arm-cpu / mobile-gpu / npu)

Pure stdlib; no engine dependency.
"""

import json
import sys

PLATFORMS = ["arm-cpu", "mobile-gpu", "npu"]


def load_coverage(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Accept either {"ops": [...]} or a bare list of op entries.
    if isinstance(data, dict) and "ops" in data:
        data = data["ops"]
    if not isinstance(data, list):
        raise ValueError(
            "coverage file must be a list of op entries or a dict with key ops")
    return data


def write_coverage(path, coverage):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coverage, f, indent=2, ensure_ascii=False)


def coverage_report(ops, backends):
    print("operator coverage report (backends: %s)" % ", ".join(backends))
    any_uncovered = False
    for entry in ops:
        if isinstance(entry, dict):
            op = entry.get("op", entry)
            cov = entry
        else:
            op = entry
            cov = {}
        bk = sorted(cov.get("backends", []))
        covered = [b for b in bk if b in backends]
        if not bk:
            covered = ["UNCOVERED"]
        if not bk or not covered:
            any_uncovered = True
        print("  %s: %s" % (op, ", ".join(covered) if covered else "UNCOVERED"))
        if cov.get("cuda_device_resident"):
            print("    (device-resident linear)")
        if cov.get("device_allowed"):
            print("    (device-delegate allowed)")
    if not any_uncovered:
        print("  all ops covered")


def main(argv):
    if len(argv) < 2:
        print("usage: check_backends.py <coverage.json> [--platform <arm-cpu|mobile-gpu|npu>]",
              file=sys.stderr)
        return 2
    path = argv[1]
    try:
        ops = load_coverage(path)
    except FileNotFoundError:
        print("coverage file not found: %s" % path, file=sys.stderr)
        return 2
    write_coverage(path, ops)  # ensure idempotent output

    print("== backend coverage ==")
    for bk in ("cpu", "cuda", "device"):
        coverage_report(ops, [bk])

    print("== device adapter status ==")
    platform = argv[2] if len(argv) > 2 else "all"
    for p in PLATFORMS:
        adapter_ok = p == "all" or (platform == p)
        print("  %-12s delegate: %s" % (p, "pluggable (wire in M4)" if adapter_ok else "not configured"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
