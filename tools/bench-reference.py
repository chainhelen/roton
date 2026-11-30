#!/usr/bin/env python3
"""Measure roton and a local llama-completion binary on one GGUF (macOS).

Fresh processes, one warmup per case/config, then rotating sequential trials.
Native timers are reported separately from whole-process wall time. No downloads.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def required(pattern, text):
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"Missing benchmark field: {pattern}")
    return match


def parse_metrics(engine, stderr):
    rss = int(required(r"(\d+)\s+maximum resident set size", stderr)[1])
    if engine == "roton":
        counts = required(r"prefill: (\d+) tok .*?generated: (\d+) tok \| decode: (\d+) steps \(([\d.]+) steps/s\)", stderr)
        prefill = float(required(r"\| prefill: ([\d.]+) ms", stderr)[1])
        steps, rate = int(counts[3]), float(counts[4])
        return dict(prompt_tokens=int(counts[1]), generated_tokens=int(counts[2]),
                    prefill_ms=prefill, decode_steps=steps, decode_steps_per_s=rate,
                    peak_rss_bytes=rss)
    prompt = required(r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens", stderr)
    decode = required(r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) runs\s*\([^\n]*?([\d.]+) tokens per second\)", stderr)
    return dict(prompt_tokens=int(prompt[2]), generated_tokens=None,
                prefill_ms=float(prompt[1]), decode_steps=int(decode[2]),
                decode_steps_per_s=float(decode[3]), peak_rss_bytes=rss)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--roton", type=Path, default=Path("target/release/roton"))
    p.add_argument("--llama", type=Path, required=True)
    p.add_argument("--llama-source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    if min(a.repeats, a.max_tokens, a.threads) < 1:
        p.error("repeats, max-tokens and threads must be positive")
    # Explicit arguments must not be overridden by a user's llama environment.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_"))}
    configs = [
        dict(name="roton-sequential", engine="roton", batch=1, kv="f32"),
        dict(name="roton-metal3-64", engine="roton", batch=64, backend="metal3", kv="f32"),
        dict(name="roton-mpp-64", engine="roton", batch=64, backend="mpp", kv="f32"),
        dict(name="llama-metal-64-f32", engine="llama", batch=64, kv="f32", flash="off"),
        dict(name="llama-metal-512-f16", engine="llama", batch=512, kv="f16", flash="auto"),
    ]
    prompts = {
        "short": "The capital of France is",
        "medium": "The capital of France is Paris. " * 16 + "The capital of France is",
        "long": "The capital of France is Paris. " * 64 + "The capital of France is",
    }

    def command(config, prompt):
        if config["engine"] == "roton":
            cmd = [str(a.roton.resolve()), "run", str(a.model.resolve()), prompt,
                   "--max-tokens", str(a.max_tokens), "--max-ctx", "1024",
                   "--prefill-batch", str(config["batch"])]
            if "backend" in config:
                cmd += ["--prefill-backend", config["backend"]]
            return cmd
        return [str(a.llama.resolve()), "-m", str(a.model.resolve()), "-p", prompt,
                "-n", str(a.max_tokens), "-c", "1024", "-b", str(config["batch"]),
                "-ub", str(config["batch"]), "-ngl", "99", "--temp", "0", "--seed", "0",
                "--top-k", "1", "--repeat-penalty", "1", "--frequency-penalty", "0",
                "--presence-penalty", "0", "-no-cnv", "--no-display-prompt", "--simple-io",
                "--perf", "-t", str(a.threads), "-tb", str(a.threads),
                "-ctk", config["kv"], "-ctv", config["kv"], "-fa", config["flash"]]

    def run(config, prompt, verbose=False):
        cmd = command(config, prompt)
        if verbose and config["engine"] == "llama":
            cmd.append("--verbose")
        start = time.perf_counter()
        result = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True,
                                env=env, timeout=180, check=True)
        wall_ms = (time.perf_counter() - start) * 1000
        err = result.stderr.decode("utf-8", errors="replace")
        metrics = parse_metrics(config["engine"], err)
        # roton appends one LF, llama-completion two. Keep all model-produced bytes.
        suffix = b"\n" if config["engine"] == "roton" else b"\n\n"
        if not result.stdout.endswith(suffix):
            raise ValueError("Unexpected CLI output trailer")
        output = result.stdout[:-len(suffix)]
        metrics.update(wall_ms=wall_ms, output_sha256=hashlib.sha256(output).hexdigest(),
                       output_text=output.decode("utf-8", errors="replace"))
        if verbose and config["engine"] == "llama":
            offload = required(r"offloaded (\d+)/(\d+) layers to GPU", err)
            if offload[1] != offload[2] or "Apple M" not in err:
                raise ValueError("Expected full model offload to Apple Metal")
            metrics["backend_evidence"] = [line.split(" I ", 1)[-1] for line in err.splitlines()
                                           if any(k in line for k in ("offloaded ", "picking default device:", "flash_attn ", "n_ubatch "))]
        return metrics

    def version(cmd):
        result = subprocess.run(cmd, text=True, capture_output=True, check=True, env=env)
        return (result.stdout + result.stderr).strip()

    report = dict(schema_version=1, measured_at_utc=datetime.now(timezone.utc).isoformat(),
                  model=a.model.name, model_sha256=sha256(a.model),
                  device=version([str(a.roton.resolve()), "info"]),
                  macos=version(["sw_vers", "-productVersion"]),
                  roton_commit=version(["git", "rev-parse", "HEAD"]),
                  roton_binary_sha256=sha256(a.roton),
                  llama_commit=version(["git", "-C", str(a.llama_source), "rev-parse", "HEAD"]),
                  llama_source_status=version(["git", "-C", str(a.llama_source), "status", "--short"]),
                  llama_version=version([str(a.llama.resolve()), "--version"]),
                  llama_binary_sha256=sha256(a.llama),
                  llama_libraries_sha256={x.name: sha256(x) for x in sorted(a.llama.parent.glob("*.dylib")) if not x.is_symlink()},
                  repeats=a.repeats, warmup_runs=1, max_tokens=a.max_tokens, max_context=1024,
                  threads=a.threads, configs=configs,
                  methodology="One fresh process per trial; one discarded warmup per case/config; measured configs rotate by trial; llama internal default warmup enabled. No chat template or prompt cache. Greedy generation. No parallel benchmark jobs.",
                  limits="Native prefill/decode timers have different boundaries and are not end-to-end latency. Wall time includes startup, loading, internal warmup, output and teardown. RSS excludes some GPU/unified memory. Output text agreement is not logit/quality parity. First output token is predicted during prefill; decode steps exclude it. Repeated synthetic prompts are not a quality workload.",
                  cases=[])
    for name, prompt in prompts.items():
        case = dict(name=name, prompt=prompt, results=[])
        report["cases"].append(case)
        for config in configs:
            warmup = run(config, prompt, verbose=True)
            case["results"].append(dict(config=config["name"], warmup=warmup, runs=[]))
        for trial in range(a.repeats):
            for index in [(trial + i) % len(configs) for i in range(len(configs))]:
                metrics = run(configs[index], prompt)
                metrics["trial"] = trial + 1
                case["results"][index]["runs"].append(metrics)
            print(f"{name}: completed trial {trial + 1}/{a.repeats}", flush=True)
        baseline = {r["output_sha256"] for r in case["results"][0]["runs"]}
        for result in case["results"]:
            runs = result["runs"]
            if len({r["prompt_tokens"] for r in runs}) != 1:
                raise ValueError("Prompt token count changed between repeats")
            result["median"] = {k: statistics.median(r[k] for r in runs) for k in
                                ("prefill_ms", "decode_steps_per_s", "wall_ms", "peak_rss_bytes")}
            result["output_matches_roton_sequential"] = {r["output_sha256"] for r in runs} == baseline
            result["stable_output"] = len({r["output_sha256"] for r in runs}) == 1
        if len({r["runs"][0]["prompt_tokens"] for r in case["results"]}) != 1:
            raise ValueError("Engine prompt token counts differ; do not compare these runs")
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2) + "\n")
        for result in case["results"]:
            print(name, result["config"], result["median"],
                  "output_match=", result["output_matches_roton_sequential"], flush=True)


if __name__ == "__main__":
    main()
