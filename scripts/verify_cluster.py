#!/usr/bin/env python3
"""Local two-process correctness check, not a two-Mac/Thunderbolt benchmark.

Uses Python's standard library only; production worker/run commands need no Python.
Writes raw logs and JSON reports, and stops only the workers this script starts.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import time


def frame(sock, body):
    sock.sendall(struct.pack("<I", len(body)) + body)


def recv_exact(sock, n):
    out = bytearray()
    while len(out) < n:
        data = sock.recv(n - len(out))
        if not data:
            raise RuntimeError("unexpected EOF")
        out.extend(data)
    return bytes(out)


def receive(sock):
    n, = struct.unpack("<I", recv_exact(sock, 4))
    if not 0 < n <= 4 * 1024 * 1024:
        raise RuntimeError("bad frame length")
    return recv_exact(sock, n)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--roton", type=Path, default=Path("target/release/roton"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.split < args.layers:
        parser.error("split must be inside the model's layer range")
    args.output.mkdir(parents=True, exist_ok=False)
    binary, model = str(args.roton.resolve()), str(args.model.resolve())
    env = dict(os.environ, ROTON_CLUSTER_TOKEN=secrets.token_hex(24))
    ports = [free_port(), free_port()]
    while ports[1] == ports[0]:
        ports[1] = free_port()
    addresses = [f"127.0.0.1:{port}" for port in ports]
    workers, logs, checks, reports = [], [], [], []
    try:
        for i, (start, end) in enumerate([(0, args.split), (args.split, args.layers)]):
            log = (args.output / f"worker-{i}.log").open("w")
            logs.append(log)
            workers.append(subprocess.Popen(
                [binary, "cluster", "worker", model, "--layers", f"{start}:{end}",
                 "--listen", addresses[i], "--max-ctx", "512"],
                env=env, stdout=log, stderr=log))
        deadline = time.monotonic() + 120
        while not all("READY " in (args.output / f"worker-{i}.log").read_text() for i in range(2)):
            if any(p.poll() is not None for p in workers):
                raise RuntimeError("worker exited; see worker logs")
            if time.monotonic() >= deadline:
                raise RuntimeError("worker startup timeout")
            time.sleep(0.1)
        print("Both workers ready", flush=True)

        def command(name, extra, expected_error=None, custom_env=None):
            result = subprocess.run([binary, "cluster"] + extra, env=custom_env or env,
                                    capture_output=True, text=True, timeout=120)
            (args.output / f"{name}.stdout.txt").write_text(result.stdout)
            (args.output / f"{name}.stderr.txt").write_text(result.stderr)
            if expected_error:
                if result.returncode == 0 or expected_error not in result.stderr:
                    raise RuntimeError(f"{name}: expected rejection; {result.stderr}")
            elif result.returncode != 0:
                raise RuntimeError(f"{name}: {result.stderr}")
            checks.append(name)
            print(f"PASS {name}", flush=True)

        for i, prompt in enumerate(["The capital of France is", "用一句话解释什么是矩阵乘法。", "Write a Rust function that adds two integers."]):
            report = args.output / f"parity-{i}.json"
            command(f"parity-{i}", ["verify", model, prompt, "--workers", ",".join(addresses),
                    "--chat", "--max-tokens", "24", "--report", str(report)])
            data = json.loads(report.read_text())
            assert data["exact_token_parity"] is True and data["generated_tokens"]
            reports.append(data)

        command("reversed-ranges", ["run", model, "hi", "--workers", ",".join(reversed(addresses))], "ranges must be ordered")
        command("missing-final-range", ["run", model, "hi", "--workers", addresses[0]], "final layer")
        command("duplicate-address", ["run", model, "hi", "--workers", ",".join([addresses[0]] * 2)], "duplicate worker")
        command("wrong-token", ["run", model, "hi", "--workers", ",".join(addresses)],
                "authentication", dict(env, ROTON_CLUSTER_TOKEN="wrong-token-for-test"))
        command("context-overflow", ["run", model, "hi", "--workers", ",".join(addresses), "--max-tokens", "1024"], "context is smaller")

        def authenticated(index):
            sock = socket.create_connection(("127.0.0.1", ports[index]), timeout=5)
            frame(sock, b"ROTON\0\x01" + env["ROTON_CLUSTER_TOKEN"].encode())
            assert receive(sock)[0] == 1
            return sock

        for name, body in [("out-of-order-position", b"\x02\x01" + struct.pack("<II", 1, 1)),
                           ("invalid-token", b"\x02\x01" + struct.pack("<II", 0, 0xFFFFFFFF))]:
            with authenticated(0) as sock:
                frame(sock, body)
                assert receive(sock)[0] == 255
            checks.append(name)
        with authenticated(0) as sock:
            sock.sendall(struct.pack("<I", 0xFFFFFFFF))
            assert receive(sock)[0] == 255
        checks.append("oversized-frame")
        with authenticated(0) as sock:
            sock.sendall(b"\x0a\x00")  # disconnect halfway through a length prefix
        checks.append("partial-frame-disconnect")
        report = args.output / "reconnected.json"
        command("reconnected", ["verify", model, "A different prompt after malformed clients:",
                "--workers", ",".join(addresses), "--max-tokens", "16", "--report", str(report)])
        data = json.loads(report.read_text())
        assert data["exact_token_parity"] is True and data["generated_tokens"]
        reports.append(data)
        snapshot = subprocess.check_output(["ps", "-o", "pid=,rss=", "-p", ",".join(str(p.pid) for p in workers)], text=True)
        summary = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   "scope": "two processes on one Mac; loopback TCP; not Thunderbolt or RDMA",
                   "layers": args.layers, "split": args.split, "checks": checks,
                   "worker_rss_snapshot_kib": snapshot.strip().splitlines(), "reports": reports}
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"{len(checks)} checks passed; reports: {args.output}", flush=True)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
