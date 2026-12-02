#!/usr/bin/env python3
"""Run fast-deconv Google Benchmarks, manage baselines, and catch performance regressions.

Outputs are stored under bench_results/<backend>/ (gitignored):
  bench_results/<backend>/runs/<timestamp>_<sha>[_<label>].json
  bench_results/<backend>/<baseline>.json

Examples:
  scripts/bench.py run cuda --save-baseline
  scripts/bench.py check cuda --filter "^Kernel/WeightedSum/" --threshold 5.0
  scripts/bench.py compare bench_results/host/baseline.json bench_results/host/runs/latest.json
  scripts/bench.py list
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = REPO_ROOT / "bench_results"

UNIT_TO_NS: dict[str, float] = {
    "ns": 1.0,
    "us": 1e3,
    "ms": 1e6,
    "s": 1e9,
}


def run_cmd_quiet(args: list[str]) -> str | None:
    try:
        res = subprocess.run(
            args,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_info() -> dict[str, Any]:
    sha = run_cmd_quiet(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
    branch = run_cmd_quiet(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    status = run_cmd_quiet(["git", "status", "--porcelain"])
    dirty = bool(status) if status is not None else None
    return {"git_sha": sha, "git_branch": branch, "git_dirty": dirty}


def gpu_name(backend: str) -> str | None:
    if backend == "cuda":
        out = run_cmd_quiet(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        return out.splitlines()[0].strip() if out else None
    if backend == "hip":
        out = run_cmd_quiet(["rocm-smi", "--showproductname", "--csv"])
        if out:
            lines = [line.strip() for line in out.splitlines() if line.strip()]
            if len(lines) >= 2:
                parts = [p.strip() for p in lines[1].split(",") if p.strip()]
                if len(parts) >= 2:
                    return parts[-1]
        return None
    return None


def benchmark_binary(backend: str, build_type: str) -> Path:
    suffix = f"{build_type.lower()}-backend_{backend}"
    return REPO_ROOT / "build" / suffix / "benchmarks" / "fast_deconv_benchmarks"


def format_time_ns(ns: float) -> str:
    if ns >= 1e9:
        return f"{ns / 1e9:.3f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.3f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.3f} us"
    return f"{ns:.1f} ns"


def execute_benchmarks(
    backend: str,
    build_type: str,
    repetitions: int,
    bench_filter: str | None,
    min_time: str | None,
    label: str | None,
    save_baseline: str | None,
    extra_args: list[str],
) -> Path:
    binary = benchmark_binary(backend, build_type)
    if not binary.is_file():
        print(
            f"error: benchmark binary not found at {binary}\n"
            f"Build it first with:\n"
            f"  ./scripts/build.sh {backend} {build_type} --benchmarks",
            file=sys.stderr,
        )
        sys.exit(2)

    meta = git_info()
    now = datetime.now(timezone.utc)
    ts = now.strftime("%Y%m%d_%H%M%S")
    tag = f"_{re.sub(r'[^A-Za-z0-9._-]+', '-', label)}" if label else ""

    runs_dir = RESULTS_ROOT / backend / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = runs_dir / f"{ts}_{meta['git_sha']}{tag}.json"

    cmd = [
        str(binary),
        f"--benchmark_repetitions={repetitions}",
        f"--benchmark_out={out_path}",
        "--benchmark_out_format=json",
    ]
    if bench_filter:
        cmd.append(f"--benchmark_filter={bench_filter}")
    if min_time:
        cmd.append(f"--benchmark_min_time={min_time}")
    cmd.extend(extra_args)

    res = subprocess.run(cmd)
    if res.returncode != 0:
        sys.exit(res.returncode)

    if not out_path.is_file():
        print(f"error: benchmark runner did not write {out_path}", file=sys.stderr)
        sys.exit(1)

    with out_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    payload["fast_deconv_meta"] = {
        "backend": backend,
        "build_type": build_type,
        "hostname": socket.gethostname(),
        "gpu": gpu_name(backend),
        "timestamp_utc": now.isoformat(),
        "filter": bench_filter,
        "repetitions": repetitions,
        "label": label,
        **meta,
    }
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    print(f"\nSaved run to {out_path.relative_to(REPO_ROOT)}")

    if save_baseline:
        baseline_name = save_baseline if save_baseline.endswith(".json") else f"{save_baseline}.json"
        baseline_path = RESULTS_ROOT / backend / baseline_name
        shutil.copy2(out_path, baseline_path)
        print(f"Saved baseline to {baseline_path.relative_to(REPO_ROOT)}")

    return out_path


def extract_metrics(path: Path, metric: str) -> tuple[dict[str, Any], dict[str, dict[str, float | None]]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    meta = data.get("fast_deconv_meta", {})
    agg_values: dict[str, dict[str, float]] = {}
    raw_values: dict[str, list[float]] = {}

    for entry in data.get("benchmarks", []):
        run_name = entry.get("run_name") or entry.get("name")
        if not run_name:
            continue
        run_type = entry.get("run_type", "iteration")
        unit = entry.get("time_unit", "ns")
        scale = UNIT_TO_NS.get(unit, 1.0)
        real_time = entry.get("real_time")
        if real_time is None:
            continue

        if run_type == "aggregate":
            agg_name = entry.get("aggregate_name")
            if agg_name in ("mean", "median", "stddev"):
                agg_values.setdefault(run_name, {})[agg_name] = float(real_time) * scale
            elif agg_name == "cv":
                # Google Benchmark stores CV as a fraction (e.g. 0.02 == 2%).
                agg_values.setdefault(run_name, {})["cv"] = float(real_time) * 100.0
        else:
            raw_values.setdefault(run_name, []).append(float(real_time) * scale)

    results: dict[str, dict[str, float | None]] = {}
    all_names = list(dict.fromkeys(list(agg_values.keys()) + list(raw_values.keys())))
    for name in all_names:
        aggs = agg_values.get(name, {})
        samples = raw_values.get(name, [])

        value: float | None = aggs.get(metric)
        if value is None and samples:
            value = statistics.median(samples) if metric == "median" else statistics.mean(samples)
        if value is None:
            continue

        cv: float | None = aggs.get("cv")
        if cv is None and len(samples) >= 2:
            mean_val = statistics.mean(samples)
            if mean_val > 0.0:
                cv = (statistics.stdev(samples) / mean_val) * 100.0

        results[name] = {"time_ns": value, "cv_pct": cv}

    return meta, results


def resolve_json_path(ref: str, backend: str | None) -> Path:
    direct = Path(ref)
    if direct.is_file():
        return direct
    if backend:
        name = ref if ref.endswith(".json") else f"{ref}.json"
        candidate = RESULTS_ROOT / backend / name
        if candidate.is_file():
            return candidate
    print(f"error: benchmark file not found: {ref}", file=sys.stderr)
    sys.exit(2)


def compare_files(
    baseline_path: Path,
    candidate_path: Path,
    metric: str,
    threshold_pct: float,
    cv_warn_pct: float,
    bench_filter: str | None,
) -> int:
    base_meta, base_map = extract_metrics(baseline_path, metric)
    cand_meta, cand_map = extract_metrics(candidate_path, metric)

    pattern = re.compile(bench_filter) if bench_filter else None
    common = [
        name
        for name in cand_map
        if name in base_map and (pattern is None or pattern.search(name))
    ]

    if not common:
        print("No matching benchmarks found in both baseline and candidate.", file=sys.stderr)
        return 2

    def fmt_meta(label: str, path: Path, meta: dict[str, Any]) -> str:
        rel = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        parts = [str(rel)]
        if meta.get("backend"):
            parts.append(f"backend={meta['backend']}")
        if meta.get("git_sha"):
            dirty = "*" if meta.get("git_dirty") else ""
            parts.append(f"sha={meta['git_sha']}{dirty}")
        if meta.get("gpu"):
            parts.append(f"gpu={meta['gpu']}")
        return f"{label:<10}: " + "  ".join(parts)

    print(fmt_meta("Baseline", baseline_path, base_meta))
    print(fmt_meta("Candidate", candidate_path, cand_meta))
    print(f"Metric    : {metric} (real_time)  |  regression threshold: +{threshold_pct:.1f}%  |  CV warn: {cv_warn_pct:.1f}%\n")

    name_width = max(len("Benchmark"), *(len(n) for n in common))
    header = (
        f"{'Benchmark':<{name_width}}  "
        f"{'Baseline':>12}  {'Candidate':>12}  {'Delta':>9}  {'CV':>7}  Status"
    )
    print(header)
    print("-" * len(header))

    regressions = 0
    improvements = 0
    noisy = 0

    for name in common:
        b_ns = base_map[name]["time_ns"]
        c_ns = cand_map[name]["time_ns"]
        assert b_ns is not None and c_ns is not None
        delta_pct = ((c_ns - b_ns) / b_ns * 100.0) if b_ns > 0.0 else 0.0
        cv_pct = cand_map[name]["cv_pct"]

        is_noisy = cv_pct is not None and cv_pct > cv_warn_pct
        if is_noisy:
            noisy += 1

        if delta_pct > threshold_pct:
            status = "REGRESSION"
            regressions += 1
        elif delta_pct < -threshold_pct:
            status = "IMPROVED"
            improvements += 1
        else:
            status = "OK"

        if is_noisy:
            status = f"{status} (NOISY)"

        cv_str = f"{cv_pct:5.1f}%" if cv_pct is not None else "    n/a"
        print(
            f"{name:<{name_width}}  "
            f"{format_time_ns(b_ns):>12}  "
            f"{format_time_ns(c_ns):>12}  "
            f"{delta_pct:+8.2f}%  "
            f"{cv_str:>7}  "
            f"{status}"
        )

    missing_in_cand = sum(1 for n in base_map if n not in cand_map and (pattern is None or pattern.search(n)))
    new_in_cand = sum(1 for n in cand_map if n not in base_map and (pattern is None or pattern.search(n)))

    print(
        f"\nSummary: {len(common)} compared, "
        f"{regressions} regression(s), {improvements} improvement(s), {noisy} noisy"
        + (f", {missing_in_cand} missing in candidate" if missing_in_cand else "")
        + (f", {new_in_cand} new in candidate" if new_in_cand else "")
    )
    return 1 if regressions > 0 else 0


def cmd_list(backend_filter: str | None) -> int:
    if not RESULTS_ROOT.is_dir():
        print("No benchmark results found under bench_results/.")
        return 0

    backends = [backend_filter] if backend_filter else sorted(p.name for p in RESULTS_ROOT.iterdir() if p.is_dir())
    if not backends:
        print("No benchmark results found under bench_results/.")
        return 0

    for backend in backends:
        bdir = RESULTS_ROOT / backend
        if not bdir.is_dir():
            continue
        print(f"=== {backend} ===")
        baselines = sorted(bdir.glob("*.json"))
        if baselines:
            print("  Baselines:")
            for p in baselines:
                meta, rows = extract_metrics(p, "median")
                sha = meta.get("git_sha", "?")
                ts = meta.get("timestamp_utc", "?")
                print(f"    {p.stem:<20}  sha={sha:<8}  n={len(rows):<3}  {ts}")
        runs_dir = bdir / "runs"
        runs = sorted(runs_dir.glob("*.json"), reverse=True)[:10] if runs_dir.is_dir() else []
        if runs:
            print("  Recent runs (up to 10):")
            for p in runs:
                meta, rows = extract_metrics(p, "median")
                sha = meta.get("git_sha", "?")
                ts = meta.get("timestamp_utc", "?")
                print(f"    {p.name:<40}  sha={sha:<8}  n={len(rows):<3}  {ts}")
        if not baselines and not runs:
            print("  (empty)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run fast-deconv Google Benchmarks and check for performance regressions."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run benchmarks and save JSON under bench_results/<backend>/runs/.")
    p_run.add_argument("backend", choices=["host", "cuda", "hip"], help="Backend build to run.")
    p_run.add_argument("--filter", dest="bench_filter", help="Google Benchmark --benchmark_filter regex.")
    p_run.add_argument("--repetitions", type=int, default=5, help="Number of repetitions (default: 5).")
    p_run.add_argument("--min-time", help="Forward to --benchmark_min_time (e.g. 0.1s or 1x).")
    p_run.add_argument("--build-type", default="Release", help="CMake build type (default: Release).")
    p_run.add_argument("--label", help="Optional label appended to the run filename.")
    p_run.add_argument(
        "--save-baseline",
        nargs="?",
        const="baseline",
        default=None,
        metavar="NAME",
        help="Also save the run as bench_results/<backend>/<NAME>.json (default NAME: baseline).",
    )
    p_run.add_argument("extra", nargs="*", help="Extra flags forwarded to fast_deconv_benchmarks (after --).")

    p_cmp = sub.add_parser("compare", help="Compare two benchmark JSON files (or baseline names).")
    p_cmp.add_argument("baseline", help="Baseline JSON path or saved baseline name (with --backend).")
    p_cmp.add_argument("candidate", help="Candidate JSON path or saved baseline name (with --backend).")
    p_cmp.add_argument("--backend", choices=["host", "cuda", "hip"], help="Backend directory for resolving short names.")
    p_cmp.add_argument("--threshold", type=float, default=5.0, help="Regression threshold in percent (default: 5.0).")
    p_cmp.add_argument("--cv-warn", type=float, default=5.0, help="Flag candidate CV above this percent (default: 5.0).")
    p_cmp.add_argument("--metric", choices=["median", "mean"], default="median", help="Aggregate metric (default: median).")
    p_cmp.add_argument("--filter", dest="bench_filter", help="Only compare benchmarks matching this regex.")

    p_chk = sub.add_parser("check", help="Run benchmarks and compare against a saved baseline.")
    p_chk.add_argument("backend", choices=["host", "cuda", "hip"], help="Backend build to run.")
    p_chk.add_argument("--baseline", default="baseline", help="Baseline name or JSON path (default: baseline).")
    p_chk.add_argument("--threshold", type=float, default=5.0, help="Regression threshold in percent (default: 5.0).")
    p_chk.add_argument("--cv-warn", type=float, default=5.0, help="Flag candidate CV above this percent (default: 5.0).")
    p_chk.add_argument("--metric", choices=["median", "mean"], default="median", help="Aggregate metric (default: median).")
    p_chk.add_argument("--filter", dest="bench_filter", help="Google Benchmark --benchmark_filter regex.")
    p_chk.add_argument("--repetitions", type=int, default=5, help="Number of repetitions (default: 5).")
    p_chk.add_argument("--min-time", help="Forward to --benchmark_min_time (e.g. 0.1s or 1x).")
    p_chk.add_argument("--build-type", default="Release", help="CMake build type (default: Release).")
    p_chk.add_argument("--label", help="Optional label appended to the run filename.")
    p_chk.add_argument("extra", nargs="*", help="Extra flags forwarded to fast_deconv_benchmarks (after --).")

    p_ls = sub.add_parser("list", help="List saved baselines and recent runs under bench_results/.")
    p_ls.add_argument("backend", nargs="?", choices=["host", "cuda", "hip"], help="Optional backend filter.")

    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        execute_benchmarks(
            backend=args.backend,
            build_type=args.build_type,
            repetitions=args.repetitions,
            bench_filter=args.bench_filter,
            min_time=args.min_time,
            label=args.label,
            save_baseline=args.save_baseline,
            extra_args=args.extra,
        )
        return 0

    if args.command == "compare":
        base = resolve_json_path(args.baseline, args.backend)
        cand = resolve_json_path(args.candidate, args.backend)
        return compare_files(
            baseline_path=base,
            candidate_path=cand,
            metric=args.metric,
            threshold_pct=args.threshold,
            cv_warn_pct=args.cv_warn,
            bench_filter=args.bench_filter,
        )

    if args.command == "check":
        base = resolve_json_path(args.baseline, args.backend)
        cand = execute_benchmarks(
            backend=args.backend,
            build_type=args.build_type,
            repetitions=args.repetitions,
            bench_filter=args.bench_filter,
            min_time=args.min_time,
            label=args.label,
            save_baseline=None,
            extra_args=args.extra,
        )
        print()
        return compare_files(
            baseline_path=base,
            candidate_path=cand,
            metric=args.metric,
            threshold_pct=args.threshold,
            cv_warn_pct=args.cv_warn,
            bench_filter=args.bench_filter,
        )

    if args.command == "list":
        return cmd_list(args.backend)

    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
