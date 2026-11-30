#!/usr/bin/env python3
"""Compare sequential, Metal 3 and MPP prefill on the same local GGUF file.

Uses only the Python standard library. Includes model-side prefill time (staging,
command submission and final logits) and process peak RSS, recorded separately.
No network access or model downloads. Output omits local paths and usernames.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/roton"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--backends", nargs="+", choices=["sequential", "metal3", "mpp"],
                        default=["sequential", "metal3", "mpp"])
    args = parser.parse_args()
    if args.repeats < 1 or not 2 <= args.batch <= 512:
        parser.error("repeats must be positive and batch must be in 2..512")
    binary = str(args.binary.resolve())
    info = subprocess.check_output([binary, "info"], text=True).strip()
    cases = {
        "short": "The capital of France is",
        "medium": "The capital of France is Paris. " * 16 + "The capital of France is",
        "long": "The capital of France is Paris. " * 64 + "The capital of France is",
    }
    report = {
        "device": info,
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "macos_version": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
        "binary_sha256": sha256_file(args.binary),
        "model": args.model.name,
        "model_sha256": sha256_file(args.model),
        "repeats": args.repeats, "warmup_runs_per_case_backend": 1,
        "max_tokens": 16, "max_context": 1024,
        "timing": "roton model-side prefill wall time; excludes process startup, model loading and streaming",
        "memory": "macOS /usr/bin/time -l peak process RSS in bytes; NOT total Metal/GPU/unified-memory residency; allocated scratch reported separately",
        "cases": [],
    }
    for name, prompt in cases.items():
        case = {"name": name, "prompt": prompt, "results": []}
        baseline = None
        for backend in args.backends:
            cmd = ["/usr/bin/time", "-l", binary, "run", str(args.model.resolve()), prompt,
                   "--max-tokens", "16", "--max-ctx", "1024", "--prefill-batch",
                   "1" if backend == "sequential" else str(args.batch)]
            if backend != "sequential":
                cmd += ["--prefill-backend", backend]
            runs = []
            for trial in range(args.repeats + 1):
                run = subprocess.run(cmd, text=True, capture_output=True, check=True)
                stat = re.search(r"prefill: (\d+) tok .*?generated: (\d+) tok", run.stderr)
                time = re.search(r"prefill: ([\d.]+) ms", run.stderr)
                rss = re.search(r"(\d+)\s+maximum resident set size", run.stderr)
                scratch = re.search(r"scratch: ([\d.]+) MiB", run.stderr)
                if not (stat and time and rss):
                    raise RuntimeError("Missing timing fields; build a binary with prefill benchmark reporting")
                if trial:
                    runs.append({"prefill_ms": float(time[1]), "peak_rss_bytes": int(rss[1]),
                                 "output_sha256": hashlib.sha256(run.stdout.encode()).hexdigest(),
                                 "generated_tokens": int(stat[2])})
            hashes = sorted({r["output_sha256"] for r in runs})
            if backend == "sequential":
                baseline = hashes
            item = {"backend": backend, "batch": 1 if backend == "sequential" else args.batch,
                    "prompt_tokens": int(stat[1]), "scratch_mib": float(scratch[1]) if scratch else 0,
                    "median_prefill_ms": statistics.median(r["prefill_ms"] for r in runs),
                    "median_peak_rss_bytes": statistics.median(r["peak_rss_bytes"] for r in runs),
                    "output_matches_sequential": hashes == baseline if baseline else None,
                    "runs": runs}
            case["results"].append(item)
            print(f"{name} / {backend}: {item['prompt_tokens']} tokens, "
                  f"{item['median_prefill_ms']:.2f} ms, output match={item['output_matches_sequential']}", flush=True)
        report["cases"].append(case)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
