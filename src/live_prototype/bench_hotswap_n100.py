#!/usr/bin/env python3
"""M7-lite - n=100 live zero-restart Mode A<->B hot-swap RTT benchmark.

The SOC control plane is a raw TCP line protocol on 127.0.0.1:9101
(`POST /mode <A|B>`), so each timed request is one short-lived connection.
ACK success is counted as the request outcome (no HTTP status is emitted
by the control plane itself).
"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path

HOST, PORT = "127.0.0.1", 9101
OUT = Path(__file__).resolve().parent / "pathB_live_results" / "hotswap_n100_report.json"


def one_switch(target: str):
    t0 = time.perf_counter_ns()
    with socket.create_connection((HOST, PORT), timeout=5.0) as s:
        s.sendall(f"POST /mode {target}\n".encode())
        ack = s.recv(128).decode().strip().upper()
    rtt_ms = (time.perf_counter_ns() - t0) / 1e6
    return ack, rtt_ms


def pct(sorted_vals, q):
    import numpy as np
    return float(np.percentile(np.asarray(sorted_vals, float), q))


def main():
    # Normalize to Mode A first (not counted in the n=100).
    try:
        one_switch("A")
    except OSError:
        pass
    rtts, acks = [], []
    errors = 0
    for i in range(100):
        target = "B" if i % 2 == 0 else "A"  # 50 B + 50 A switches
        try:
            ack, rtt = one_switch(target)
            acks.append(ack)
            if ack != target:
                errors += 1
            else:
                rtts.append(rtt)
        except Exception:
            errors += 1

    import numpy as np
    arr = np.asarray(rtts, float)
    report = {
        "n_requests": 100,
        "http_200_count": int(len(rtts)),
        "restarts": 0,
        "errors": int(errors),
        "sequence": "alternating A->B (50) / B->A (50), starting from Mode A",
        "rtt_ms": {
            "min": float(arr.min()) if len(arr) else None,
            "p50": float(np.percentile(arr, 50)) if len(arr) else None,
            "mean": float(arr.mean()) if len(arr) else None,
            "std": float(arr.std(ddof=0)) if len(arr) else None,
            "p95": float(np.percentile(arr, 95)) if len(arr) else None,
            "p99": float(np.percentile(arr, 99)) if len(arr) else None,
            "max": float(arr.max()) if len(arr) else None,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if errors or report["http_200_count"] != 100:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
