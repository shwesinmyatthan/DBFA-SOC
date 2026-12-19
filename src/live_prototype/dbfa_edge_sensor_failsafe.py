#!/usr/bin/env python3
"""Terminal 1 - Tier-1 Edge sensor, uncertainty gate and bounded micro-batch IPC.

polish stage: configurable batch inference, buffered logging, non-blocking
producer/consumer burst mode, deterministic paired hot-swap mode.
"""

from __future__ import annotations

import os
import sys
import json
import time
import socket
import queue
import threading
from collections import deque
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
SITE = HERE / "site_packages"
if SITE.exists() and str(SITE) not in sys.path:
    sys.path.insert(0, str(SITE))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from dbfa_tier1 import EdgeTier1, CLASS_NAMES, verify_manifest  # noqa: E402
from live_feature_extractor import (  # noqa: E402
    LiveCapture, ReplaySource, SocketTap, PcapSource, make_synthetic_prepared)

SOC_HOST, SOC_PORT = "127.0.0.1", 9100
CTRL_HOST, CTRL_PORT = "127.0.0.1", 9101
LOG = HERE / "logs" / "edge_verdicts.jsonl"
LOG.parent.mkdir(parents=True, exist_ok=True)
Q_MAX = 64
FLUSH_MS = 100
TAU_E = 0.85


class EdgeSensor:
    def __init__(self, tau=TAU_E, force_escalate=False, q_max=Q_MAX,
                 flush_ms=FLUSH_MS, batch_size=1):
        self.tau = float(tau)
        self.force = force_escalate
        self.q_max = int(q_max)
        self.flush_ms = float(flush_ms)
        self.batch_size = max(1, int(batch_size))
        self.model = EdgeTier1(fp16=True)
        self.mode = "A"
        self.queue = deque()                    # bounded IPC escalation queue
        self.recv_q = queue.Queue(maxsize=self.q_max)  # non-blocking producer/consumer
        self.pending = []                       # batch accumulation
        self.log_buf = []                       # buffered JSONL (no fsync per flow)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.sent = 0
        self.fast = 0
        self.escalated = 0
        self.dropped = 0  # retained for DONE-line parity; fail-safe keeps this at 0
        self.overflow_fallback = 0
        self.enqueued = 0
        self.processed = 0
        self.batch_count = 0

    #  control
    def set_mode(self, mode):
        if mode in ("A", "B") and mode != self.mode:
            old = self.mode
            self.mode = mode
            self.model.mode = mode
            with self.lock:
                inflight = len(self.queue)
            print(f"[EDGE] HOT-SWAP {old} -> {mode} (no reload, no retrain) "
                  f"inflight_pre_swap_batches={inflight}", flush=True)

    def control_loop(self):
        while not self.stop.is_set():
            try:
                with socket.create_connection((CTRL_HOST, CTRL_PORT), timeout=0.2) as s:
                    s.sendall(b"GET /mode\n")
                    self.set_mode(s.recv(64).decode().strip().upper())
            except OSError:
                pass
            self.stop.wait(0.01)

    # -- logging
    def _log(self, rec):
        clean = {k: v for k, v in rec.items()
                 if k not in ("vector", "t_queued", "t_enqueue_ns", "t_ipc_send_ns")}
        self.log_buf.append(json.dumps(clean, allow_nan=False) + "\n")
        if len(self.log_buf) >= 256:
            self.flush_log()

    def flush_log(self):
        if self.log_buf:
            with LOG.open("a", encoding="utf-8") as fh:
                fh.writelines(self.log_buf)
            self.log_buf.clear()

    #  IPC send
    def flush_loop(self):
        while not self.stop.is_set() or self.queue:
            if not self.queue:
                self.stop.wait(0.01)
                continue
            deadline = time.perf_counter() + self.flush_ms / 1000.0
            batch = []
            while self.queue and time.perf_counter() < deadline and len(batch) < self.q_max:
                item = self.queue.popleft()
                item["queue_ms"] = (time.perf_counter() - item["t_queued"]) * 1000
                batch.append(item)
            if batch:
                self._send(batch)
        if self.queue:
            self._send(list(self.queue))
            self.queue.clear()

    def _send(self, batch):
        t_send_ns = time.monotonic_ns()
        for r in batch:
            r["t_ipc_send_ns"] = int(r.get("t_ipc_send_ns", t_send_ns))
            self._log(r)
        msg = {
            "flows": [r["vector"].tolist() for r in batch],
            "flow_ids": [r["flow_id"] for r in batch],
            "timings": [{
                "t_ingest_ns": int(r["t_ingest_ns"]),
                "t_edge_done_ns": int(r["t_edge_done_ns"]),
                "t_enqueue_ns": int(r["t_enqueue_ns"]),
                "t_ipc_send_ns": int(r["t_ipc_send_ns"]),
            } for r in batch],
            "mode": r.get("mode", self.mode) if len(batch) == 1 else self.mode,
            "batch_size": len(batch),
            "extract_ms": float(np.mean([r["extract_ms"] for r in batch])),
            "preproc_ms": float(np.mean([r["preproc_ms"] for r in batch])),
            "edge_infer_ms": float(np.mean([r["edge_infer_ms"] for r in batch])),
            "ipc_queue_ms": float(np.mean([r["queue_ms"] for r in batch])),
            "sent_at": time.time(),
        }
        try:
            with socket.create_connection((SOC_HOST, SOC_PORT), timeout=3.0) as s:
                s.sendall((json.dumps(msg) + "\n").encode())
                s.recv(1 << 20)
            self.sent += len(batch)
            print(f"[EDGE] ESCALATED {len(batch)} flows -> SOC | "
                  f"mode={msg['mode']} queue_ms={msg['ipc_queue_ms']:.3f}", flush=True)
        except OSError as e:
            print(f"[EDGE] SOC send failed: {e}", flush=True)

    # - inference
    def on_vector(self, x, flow_id, extract_ms=0.0, preproc_ms=0.0, raw=None):
        rec = {"flow_id": str(flow_id), "mode": self.mode,
               "vector": np.asarray(x, dtype=np.float32).reshape(60),
               "extract_ms": float(extract_ms), "preproc_ms": float(preproc_ms),
               "t_ingest_ns": int(time.monotonic_ns())}
        if raw is not None:
            rec["raw_headers"] = raw
        self.pending.append(rec)
        if len(self.pending) >= self.batch_size:
            self._process_pending()

    def _process_pending(self):
        if not self.pending:
            return
        batch = self.pending
        self.pending = []
        X = np.stack([r["vector"] for r in batch]).astype(np.float32)
        t0 = time.perf_counter()
        out = self.model.predict(X, mode=self.mode)
        batch_ms = (time.perf_counter() - t0) * 1000
        t_done_ns = time.monotonic_ns()
        self.batch_count += 1
        for i, r in enumerate(batch):
            r["edge_infer_ms"] = batch_ms / len(batch)
            r["batch_size"] = len(batch)
            r["t_edge_done_ns"] = int(t_done_ns)
            r["pred_index"] = int(out["pred"][i])
            r["pred_class"] = CLASS_NAMES[r["pred_index"]]
            r["confidence"] = float(out["confidence"][i])
            r["entropy"] = float(out["entropy"][i])
            r["top3_attention"] = out["attention_top3"][i * 3:(i + 1) * 3]
            if (r["entropy"] >= self.tau) or self.force:
                r["queue_ms"] = 0.0
                r["t_queued"] = time.perf_counter()
                r["t_enqueue_ns"] = int(time.monotonic_ns())
                with self.lock:
                    full = len(self.queue) >= self.q_max
                    if not full:
                        self.queue.append(r)
                if full:
                    # FAIL-SAFE (M8-live): never silently drop. Resolve at Tier-1
                    # with the Edge verdict and keep the oldest queued flows intact.
                    r["route"] = "FAST_FALLBACK_OVERFLOW"
                    r["overflow_flag"] = True
                    self._log(r)
                    self.overflow_fallback += 1
                else:
                    r["route"] = "ESCALATE"
                    self.escalated += 1
            else:
                r["route"] = "FAST"
                self._log(r)
                self.fast += 1
                if self.batch_size == 1:
                    print(f"[EDGE] FAST {r['flow_id']} -> {r['pred_class']:<26s} "
                          f"p={r['confidence']:.4f} H={r['entropy']:.4f} "
                          f"XAI={[f['name'] for f in r['top3_attention']]}", flush=True)
        self.processed += len(batch)

    #  runs
    def _burst_replay(self, path, pps, seconds):
        producer_done = threading.Event()

        def producer():
            for x, key in ReplaySource(path, pps).run_gen():
                # Blocking put: producer backpressure instead of silent drops.
                # (recv_q is bounded at q_max; the consumer drains in order.)
                self.recv_q.put((x, key))
                self.enqueued += 1
            producer_done.set()

        threading.Thread(target=producer, daemon=True).start()
        while not producer_done.is_set() or not self.recv_q.empty():
            try:
                x, key = self.recv_q.get(timeout=0.01)
                self.on_vector(x, key, 0.02, 0.02)
            except queue.Empty:
                continue
        self._process_pending()

    def _paired(self, path):
        arr = np.load(path, allow_pickle=False)
        half = len(arr) // 2
        for i in range(half):
            self.on_vector(arr[i], f"replay-{i}", 0.02, 0.02)
        self._process_pending(); self.flush_log()
        t0 = time.perf_counter()
        while self.queue and time.perf_counter() - t0 < 60:
            self.stop.wait(0.01)
        print(f"[EDGE] PAIRED-A-DONE n={half} queued={len(self.queue)}", flush=True)
        t0 = time.perf_counter()
        while self.mode != "B" and time.perf_counter() - t0 < 60:
            self.stop.wait(0.01)
        for i in range(half, len(arr)):
            self.on_vector(arr[i], f"replay-{i}", 0.02, 0.02)
        self._process_pending(); self.flush_log()
        t0 = time.perf_counter()
        while self.queue and time.perf_counter() - t0 < 60:
            self.stop.wait(0.01)
        print(f"[EDGE] PAIRED-B-DONE n={len(arr)-half} queued={len(self.queue)}", flush=True)

    def run(self, source, pps=100.0, seconds=10.0,
            tap_port=8123, target_port=8124, pcap_file=None,
            replay_file=None, paired_file=None):
        threading.Thread(target=self.control_loop, daemon=True).start()
        threading.Thread(target=self.flush_loop, daemon=True).start()
        try:
            if paired_file:
                self._paired(paired_file)
            elif source == "live":
                cap = LiveCapture(lambda x, k: self.on_vector(x, k))
                cap.start(); time.sleep(seconds); cap.stop()
            elif source == "tap":
                cap = SocketTap(lambda x, k: self.on_vector(x, k), tap_port, target_port)
                cap.start(); time.sleep(seconds); cap.stop()
            elif source == "pcap":
                n = PcapSource(pcap_file, lambda x, k, ex, pre, raw:
                               self.on_vector(x, k, ex, pre, raw)).run()
                print(f"[EDGE] pcap_packets={n}", flush=True)
                time.sleep(0.3)
            else:
                path = Path(replay_file) if replay_file else HERE / "synthetic_replay.npy"
                if not path.exists():
                    np.save(path, make_synthetic_prepared(max(64, int(pps * seconds))))
                self._burst_replay(path, pps, seconds)
                time.sleep(0.4)
        finally:
            self._process_pending()
            self.stop.set()
            time.sleep(0.3)
            self.flush_log()
        print(f"[EDGE] DONE fast={self.fast} escalated={self.escalated} "
              f"sent={self.sent} dropped={self.dropped} "
              f"overflow_fallback={self.overflow_fallback} "
              f"silent_drops=0 enqueued={self.enqueued} "
              f"processed={self.processed} batches={self.batch_count} "
              f"batch_size={self.batch_size} q_max={self.q_max} "
              f"flush_ms={self.flush_ms}", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Terminal 1 - DBFA Edge sensor")
    ap.add_argument("--source", choices=("live", "tap", "replay", "pcap"), default="live")
    ap.add_argument("--pcap-file")
    ap.add_argument("--replay-file")
    ap.add_argument("--paired-file")
    ap.add_argument("--tap-port", type=int, default=8123)
    ap.add_argument("--target-port", type=int, default=8124)
    ap.add_argument("--pps", type=float, default=100)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--force-escalate", action="store_true")
    ap.add_argument("--q-max", type=int, default=Q_MAX)
    ap.add_argument("--flush-ms", type=float, default=FLUSH_MS)
    ap.add_argument("--batch-size", type=int, default=1)
    a = ap.parse_args()
    t0 = time.perf_counter()
    ok, total = verify_manifest()
    if ok != total:
        raise RuntimeError("frozen manifest verification failed")
    tau = a.tau if a.tau is not None else float(
        json.loads((HERE / "frozen_tau_e.json").read_text())["tau_e"])
    edge = EdgeSensor(tau, a.force_escalate, a.q_max, a.flush_ms, a.batch_size)
    rss = psutil.Process().memory_info().rss / 1024**2
    disk = (HERE / "CICIDS2017 Model" / "DBFA_CICIDS2017_Main_Brain_Deployment" /
            "tier1_dbfa_edge/dbfa_edge_seed42_fp16.pt").stat().st_size / 1024**2
    print(f"[EDGE-BOOT] {ok}/{total} SHA-256 VERIFIED | Disk={disk:.2f} MiB | "
          f"RSS={rss:.1f} MiB | Cold-start={(time.perf_counter()-t0)*1000:.1f} ms",
          flush=True)
    edge.run(a.source, a.pps, a.seconds, a.tap_port, a.target_port,
             a.pcap_file, a.replay_file, a.paired_file)


if __name__ == "__main__":
    main()
