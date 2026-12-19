#!/usr/bin/env python3
"""Live packet-to-60D feature extractor for the frozen DBFA-DBFA-SOC bundle.

READ-ONLY on frozen deployment/historical files. All state stays in phase6.
"""

from __future__ import annotations

import os
import json
import time
import math
import socket
import threading
from pathlib import Path
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
SCALER_JSON = HERE / "frozen_scaler_v4_params.json"
AUDIT_JSON = HERE / "frozen_v4_prep_audit.json"
MEDIAN_JSON = HERE / "frozen_v4_imputation_medians.json"

BINARY_DERIVED = {"v4_win_bwd_missing", "v4_is_web_port", "v4_is_ephemeral"}
DERIVED_FORMULAS = {
    "v4_pkt_asym": "derived_pkt_asym", "v4_byte_asym": "derived_byte_asym",
    "v4_fwd_bpp": "derived_fwd_bpp", "v4_bwd_bpp": "derived_bwd_bpp",
    "v4_bpp_ratio": "derived_bpp_ratio", "v4_win_ratio": "derived_win_ratio",
    "v4_win_bwd_missing": "derived_win_bwd_missing",
    "v4_hdr_to_payload": "derived_hdr_to_payload",
    "v4_flow_iat_cv": "derived_flow_iat_cv", "v4_fwd_iat_cv": "derived_fwd_iat_cv",
    "v4_pkt_len_cv": "derived_pkt_len_cv", "v4_active_frac": "derived_active_frac",
    "v4_act_data_frac": "derived_act_data_frac",
    "v4_is_web_port": "derived_is_web_port", "v4_is_ephemeral": "derived_is_ephemeral",
}
NAME_TO_V4 = {v: k for k, v in DERIVED_FORMULAS.items()}


class FrozenPreprocessor:
    """Replays the exact V4 training transformations using frozen parameters."""

    def __init__(self):
        self.scaler = json.loads(SCALER_JSON.read_text(encoding="utf-8"))
        self.audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        med = json.loads(MEDIAN_JSON.read_text(encoding="utf-8"))
        self.raw_names = list(med["features"])
        self.medians = np.asarray(med["medians"], dtype=np.float64)
        self.raw_index = {n: i for i, n in enumerate(self.raw_names)}
        self.feature_names = list(self.scaler["features"])
        assert self.feature_names == self.audit["features"]
        self.mean = np.asarray(self.scaler["mean_"], dtype=np.float64)
        self.scale = np.asarray(self.scaler["scale_"], dtype=np.float64)
        self.base46 = list(self.audit["base46"])
        self.derived_kept = list(self.audit["engineered_kept"])
        self.all_names = self.base46 + self.derived_kept
        assert self.all_names == self.feature_names
        self.signed = set(self.audit["signed_log_features"])
        self.clip = {k: (v["lower_clip"], v["upper_clip"])
                     for k, v in self.audit["clip_diagnostics"].items()}
        self.binary = np.array([n in BINARY_DERIVED for n in self.all_names])

    def _derived(self, d):
        g = lambda n: float(d[n])
        out = {}
        fp, bp = g("Total Fwd Packets"), g("Total Backward Packets")
        fl, bl = g("Total Length of Fwd Packets"), g("Total Length of Bwd Packets")
        wf, wb = g("Init_Win_bytes_forward"), g("Init_Win_bytes_backward")
        hdr = g("Fwd Header Length")
        fbpp = max(fl, 0.0) / (max(fp, 0.0) + 1.0)
        bbpp = max(bl, 0.0) / (max(bp, 0.0) + 1.0)
        out["derived_pkt_asym"] = (fp - bp) / (abs(fp) + abs(bp) + 1.0)
        out["derived_byte_asym"] = (fl - bl) / (abs(fl) + abs(bl) + 1.0)
        out["derived_fwd_bpp"] = fbpp
        out["derived_bwd_bpp"] = bbpp
        out["derived_bpp_ratio"] = np.log1p(fbpp) - np.log1p(bbpp)
        out["derived_win_ratio"] = (np.log1p(max(wf, 0.0))
                                    - np.log1p(max(wb, 0.0)))
        out["derived_win_bwd_missing"] = float(wb < 0.0)
        out["derived_hdr_to_payload"] = max(hdr, 0.0) / (max(fl, 0.0) + max(hdr, 0.0) + 1.0)
        out["derived_flow_iat_cv"] = max(g("Flow IAT Std"), 0.0) / (abs(g("Flow IAT Mean")) + 1.0)
        out["derived_fwd_iat_cv"] = max(g("Fwd IAT Std"), 0.0) / (abs(g("Fwd IAT Mean")) + 1.0)
        out["derived_pkt_len_cv"] = max(g("Packet Length Std"), 0.0) / (abs(g("Packet Length Mean")) + 1.0)
        out["derived_active_frac"] = float(np.clip(max(g("Fwd IAT Total"), 0.0) /
                                                    (max(g("Flow Duration"), 0.0) + 1.0), 0.0, 2.0))
        out["derived_act_data_frac"] = float(np.clip(max(g("act_data_pkt_fwd"), 0.0) /
                                                      (max(fp, 0.0) + 1.0), 0.0, 2.0))
        out["derived_is_web_port"] = float(int(round(g("Destination Port"))) in (80, 443, 8080))
        out["derived_is_ephemeral"] = float(g("Destination Port") >= 49152.0)
        return out

    def transform(self, raw_dict):
        """raw_dict: mapping raw CICIDS feature name -> numeric value. Returns (1,60) float32."""
        vec = np.full(len(self.raw_names), np.nan, dtype=np.float64)
        for k, v in raw_dict.items():
            j = self.raw_index.get(k)
            if j is not None:
                try:
                    vec[j] = float(v)
                except (TypeError, ValueError):
                    pass
        vec[~np.isfinite(vec)] = self.medians[~np.isfinite(vec)]
        vals = {n: vec[i] for i, n in enumerate(self.raw_names)}
        vals.update(self._derived(vals))
        for v4_name, derived_name in DERIVED_FORMULAS.items():
            vals[v4_name] = vals[derived_name]
        x = np.asarray([vals[n] for n in self.all_names], dtype=np.float64)

        # Non-destructive quantile clipping (binary indicators untouched).
        for i, name in enumerate(self.all_names):
            if self.binary[i] or name not in self.clip:
                continue
            lo, hi = self.clip[name]
            x[i] = min(max(x[i], lo), hi)

        # Signed log1p on the exact train-skewed continuous columns.
        for i, name in enumerate(self.all_names):
            if name in self.signed and not self.binary[i]:
                x[i] = np.sign(x[i]) * np.log1p(abs(x[i]))

        z = (x - self.mean) / self.scale
        out = np.ascontiguousarray(z.reshape(1, -1), dtype=np.float32)
        assert out.shape == (1, 60) and np.isfinite(out).all()
        return out


class FlowState:
    """Bidirectional flow accumulator keyed by a canonical 5-tuple."""

    def __init__(self, key, t, fwd_endpoint=None, first_dport=0.0):
        self.key = key
        # CICFlowMeter convention: first-seen (SYN/initiator) endpoint is forward.
        self.fwd_endpoint = tuple(fwd_endpoint) if fwd_endpoint else None
        self.first_dport = float(first_dport)
        self.start = self.last = float(t)
        self.pkts = 0
        self.fwd_pkts = self.bwd_pkts = 0
        self.fwd_len, self.bwd_len = [], []
        self.fwd_times, self.bwd_times, self.all_times = [], [], []
        self.fwd_iat, self.bwd_iat, self.all_iat = [], [], []
        self.flags = defaultdict(int)
        self.win_fwd, self.win_bwd = [], []
        self.min_seg_fwd = 0.0
        self.fwd_fin_seen = False
        self.bwd_fin_seen = False
        self.final_ack_seen = False

    def add(self, ts, length, is_fwd, flags, window, tcp_header_len=0):
        ts = float(ts)
        arr_t = self.fwd_times if is_fwd else self.bwd_times
        arr_l = self.fwd_len if is_fwd else self.bwd_len
        arr_i = self.fwd_iat if is_fwd else self.bwd_iat
        if arr_t:
            arr_i.append(max(0.0, ts - arr_t[-1]))
        if self.all_times:
            self.all_iat.append(max(0.0, ts - self.all_times[-1]))
        arr_t.append(ts); arr_l.append(float(length)); self.all_times.append(ts)
        self.pkts += 1
        if is_fwd:
            self.fwd_pkts += 1
            if window:
                self.win_fwd.append(float(window))
        else:
            self.bwd_pkts += 1
            if window:
                self.win_bwd.append(float(window))
        for f in flags:
            self.flags[f] += 1
        if "F" in flags:
            if is_fwd:
                self.fwd_fin_seen = True
            else:
                self.bwd_fin_seen = True
        if self.fwd_fin_seen and self.bwd_fin_seen and "A" in flags:
            self.final_ack_seen = True
        if is_fwd and tcp_header_len > 0:
            self.min_seg_fwd = (float(tcp_header_len) if self.min_seg_fwd == 0.0
                                else min(self.min_seg_fwd, float(tcp_header_len)))
        self.last = ts

    @staticmethod
    def _stats(v):
        if not v:
            return 0.0, 0.0, 0.0, 0.0
        a = np.asarray(v, dtype=np.float64)
        return float(a.mean()), float(a.std()), float(a.max()), float(a.min())

    def to_raw(self):
        fm, fs, fmax, fmin = self._stats(self.fwd_len)
        bm, bs, bmax, bmin = self._stats(self.bwd_len)
        im, istd, imax, imin = self._stats(self.all_iat)
        fim, fist, _, fmin_i = self._stats(self.fwd_iat)
        bim, bist, bmax_i, _ = self._stats(self.bwd_iat)
        dur = max(0.0, self.last - self.start)
        all_len = self.fwd_len + self.bwd_len
        pm, ps, pmax, pmin = self._stats(all_len)
        out = {n: 0.0 for n in PREPROC.raw_names}
        src, sport, dst, dport, proto = self.key
        d = {
            "Destination Port": self.first_dport, "Flow Duration": dur * 1e6,
            "Total Fwd Packets": float(self.fwd_pkts),
            "Total Length of Fwd Packets": float(sum(self.fwd_len)),
            "Fwd Packet Length Max": fmax, "Fwd Packet Length Min": fmin,
            "Fwd Packet Length Mean": fm, "Fwd Packet Length Std": fs,
            "Bwd Packet Length Max": bmax, "Bwd Packet Length Min": bmin,
            "Bwd Packet Length Mean": bm, "Bwd Packet Length Std": bs,
            "Flow Bytes/s": sum(all_len) / max(dur, 1e-6),
            "Flow Packets/s": self.pkts / max(dur, 1e-6),
            "Flow IAT Mean": im, "Flow IAT Std": istd, "Flow IAT Max": imax, "Flow IAT Min": imin,
            "Fwd IAT Mean": fim, "Fwd IAT Std": fist, "Fwd IAT Min": fmin_i,
            "Bwd IAT Total": float(sum(self.bwd_iat)), "Bwd IAT Mean": bim,
            "Bwd IAT Std": bist, "Bwd IAT Max": bmax_i,
            "Fwd PSH Flags": float(self.flags.get("P", 0)),
            "Fwd Header Length": 20.0 * self.fwd_pkts, "Bwd Header Length": 20.0 * self.bwd_pkts,
            "Bwd Packets/s": self.bwd_pkts / max(dur, 1e-6),
            "Min Packet Length": pmin, "Max Packet Length": pmax,
            "Packet Length Mean": pm, "Packet Length Std": ps, "Packet Length Variance": ps * ps,
            "FIN Flag Count": float(self.flags.get("F", 0)),
            "PSH Flag Count": float(self.flags.get("P", 0)),
            "ACK Flag Count": float(self.flags.get("A", 0)),
            "URG Flag Count": float(self.flags.get("U", 0)),
            "Down/Up Ratio": self.bwd_pkts / max(1, self.fwd_pkts),
            "Init_Win_bytes_forward": float(self.win_fwd[0]) if self.win_fwd else 0.0,
            "Init_Win_bytes_backward": float(self.win_bwd[0]) if self.win_bwd else -1.0,
            "act_data_pkt_fwd": float(max(0, self.fwd_pkts - 1)),
            "min_seg_size_forward": float(self.min_seg_fwd),
            "Active Mean": im, "Active Std": istd, "Active Max": imax,
            "Active Min": fmin_i, "Idle Std": istd, "Idle Min": fmin_i,
        }
        out.update(d)
        return out


PREPROC = FrozenPreprocessor()


class FlowAggregator:
    def __init__(self, idle_timeout=2.0, max_pkts=4096):
        self.flows = {}
        self.idle = idle_timeout
        self.max_pkts = max_pkts
        self.lock = threading.Lock()

    @staticmethod
    def key(pkt):
        from scapy.layers.inet import IP, TCP, UDP
        if not pkt.haslayer(IP):
            return None
        ip = pkt[IP]
        proto = 6 if pkt.haslayer(TCP) else 17 if pkt.haslayer(UDP) else 0
        if not proto:
            return None
        l4 = pkt[TCP] if proto == 6 else pkt[UDP]
        a = (ip.src, int(l4.sport))
        b = (ip.dst, int(l4.dport))
        if a <= b:
            return (a[0], a[1], b[0], b[1], proto)
        return (b[0], b[1], a[0], a[1], proto)

    def on_packet(self, pkt, emit):
        key = self.key(pkt)
        if key is None:
            return
        from scapy.layers.inet import IP, TCP, UDP
        ts = float(pkt.time)
        l4 = pkt[TCP] if pkt.haslayer(TCP) else pkt[UDP]
        src_ep = (pkt[IP].src, int(l4.sport))
        dport = int(l4.dport)
        flags = str(pkt[TCP].flags) if pkt.haslayer(TCP) else ""
        win = int(pkt[TCP].window) if pkt.haslayer(TCP) else 0
        tcp_hdr = int(pkt[TCP].dataofs) * 4 if pkt.haslayer(TCP) else 0
        length = int(pkt[IP].len) if hasattr(pkt[IP], "len") else len(pkt)
        with self.lock:
            st = self.flows.get(key)
            if st is None:
                st = FlowState(key, ts, src_ep, dport)
                self.flows[key] = st
            is_fwd = (st.fwd_endpoint is None or src_ep == st.fwd_endpoint)
            st.add(ts, length, is_fwd, flags, win, tcp_hdr)
            # Only complete after BOTH FINs + final ACK; EOF/idle also flush.
            complete = (st.fwd_fin_seen and st.bwd_fin_seen and st.final_ack_seen)
            expire = (ts - st.last > self.idle) or st.pkts >= self.max_pkts or \
                     complete or "R" in flags
        if expire:
            with self.lock:
                st = self.flows.pop(key, None)
            if st is not None:
                emit(st)


def raw_header_dict(st):
    raw = st.to_raw()
    keys = ("Destination Port", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
            "Fwd Header Length", "Bwd Header Length", "min_seg_size_forward",
            "FIN Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count")
    return {k: float(raw[k]) for k in keys}


def prepared_from_flow_timed(st):
    t0 = time.perf_counter()
    raw = st.to_raw()
    t1 = time.perf_counter()
    x = PREPROC.transform(raw)
    t2 = time.perf_counter()
    return x, (t1 - t0) * 1000, (t2 - t1) * 1000, raw_header_dict(st)


def prepared_from_flow(st):
    return PREPROC.transform(st.to_raw())


class LiveCapture:
    """Scapy AsyncSniffer feed; emits prepared (1,60) arrays via callback."""

    def __init__(self, callback, iface="lo", idle=2.0):
        self.callback = callback
        self.iface = iface
        self.agg = FlowAggregator(idle)
        self.sniffer = None

    def start(self):
        from scapy.all import AsyncSniffer
        try:
            self.sniffer = AsyncSniffer(iface=self.iface, filter="tcp or udp",
                                        prn=self._packet, store=False)
            self.sniffer.start()
        except PermissionError:
            print("[LIVE] raw-socket capture needs CAP_NET_RAW/root; use --source tap",
                  flush=True)
            self.sniffer = None

    def _packet(self, pkt):
        self.agg.on_packet(pkt, lambda st: self.callback(prepared_from_flow(st), st.key))

    def stop(self):
        if self.sniffer:
            try:
                self.sniffer.stop()
            except Exception as e:
                print(f"[LIVE] sniffer stop: {e}", flush=True)


class SocketTap:
    """Unprivileged loopback TCP tap: observes a local HTTP connection and feeds
    the SAME FlowState -> 60-D pipeline as the raw sniffer (no CAP_NET_RAW needed)."""

    def __init__(self, callback, listen_port=8123, target_port=8124,
                 host="127.0.0.1"):
        self.callback = callback
        self.host = host
        self.listen_port = int(listen_port)
        self.target_port = int(target_port)
        self.sock = None
        self.running = False

    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.host, self.listen_port))
        self.sock.listen(32)
        self.running = True
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self):
        while self.running:
            try:
                c, addr = self.sock.accept()
            except OSError:
                break
            threading.Thread(target=self._pump, args=(c, addr), daemon=True).start()

    def _pump(self, client, addr):
        upstream = None
        st = None
        try:
            upstream = socket.create_connection((self.host, self.target_port), timeout=5)
            key = (addr[0], int(addr[1]), self.host, self.target_port, 6)
            st = FlowState(key, time.time(), (addr[0], int(addr[1])),
                           float(self.target_port))
            client.settimeout(1.0); upstream.settimeout(1.0)
            while True:
                got = False
                try:
                    data = client.recv(65536)
                    if data:
                        st.add(time.time(), len(data) + 54, True, "PA", 64240)
                        upstream.sendall(data)
                        got = True
                    else:
                        break
                except socket.timeout:
                    pass
                try:
                    data = upstream.recv(65536)
                    if data:
                        st.add(time.time(), len(data) + 54, False, "PA", 65535)
                        client.sendall(data)
                        got = True
                    else:
                        break
                except socket.timeout:
                    pass
                if not got and (time.time() - st.last > 2.0):
                    break
        except OSError:
            pass
        finally:
            for s in (client, upstream):
                try:
                    if s:
                        s.close()
                except OSError:
                    pass
            if st is not None and st.pkts:
                self.callback(prepared_from_flow(st), st.key)

    def stop(self):
        self.running = False
        if self.sock:
            self.sock.close()


class PcapSource:
    """Genuine L3/L4 extraction from a saved PCAP via scapy PcapReader."""

    def __init__(self, path, callback, idle=2.0):
        self.path = str(path)
        self.callback = callback
        self.agg = FlowAggregator(idle)

    def run(self):
        from scapy.layers.inet import IP, TCP  # register dissectors BEFORE reading
        from scapy.layers.l2 import Ether
        from scapy.utils import PcapReader
        n = 0
        with PcapReader(self.path) as reader:
            for pkt in reader:
                n += 1
                def emit(st):
                    x, ex, pre, raw = prepared_from_flow_timed(st)
                    self.callback(x, st.key, ex, pre, raw)
                self.agg.on_packet(pkt, emit)
        for st in list(self.agg.flows.values()):
            x, ex, pre, raw = prepared_from_flow_timed(st)
            self.callback(x, st.key, ex, pre, raw)
        self.agg.flows.clear()
        return n


class ReplaySource:
    """Paced replay of pre-prepared (N,60) arrays for deterministic stress tests."""

    def __init__(self, path, pps=100.0):
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        assert arr.shape[1] == 60
        self.arr = arr.astype(np.float32)
        self.pps = float(pps)

    def run_gen(self, stop_event=None):
        """Generator yielding (vector, flow_id) at the configured paced rate."""
        interval = 1.0 / max(1.0, self.pps)
        for i in range(len(self.arr)):
            if stop_event is not None and stop_event.is_set():
                break
            yield self.arr[i:i + 1], f"replay-{i}"
            time.sleep(interval)

    def run(self, callback, stop_event=None):
        for x, key in self.run_gen(stop_event):
            callback(x, key)


def make_synthetic_prepared(n=64, seed=7):
    """Deterministic, finite prepared vectors for integration testing only."""
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.normal(0, 0.5, size=(n, 60)), dtype=np.float32)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Live / replay 60-D feature source")
    ap.add_argument("--mode", choices=("live", "replay", "tap", "pcap"), default="live")
    ap.add_argument("--pcap-file")
    ap.add_argument("--tap-port", type=int, default=8123)
    ap.add_argument("--target-port", type=int, default=8124)
    ap.add_argument("--replay-file")
    ap.add_argument("--pps", type=float, default=100)
    ap.add_argument("--seconds", type=float, default=10)
    a = ap.parse_args()
    count = [0]
    def show(x, key, ex=0.0, pre=0.0, raw=None):
        count[0] += 1
        print(json.dumps({"flow": str(key), "shape": list(x.shape),
                          "finite": bool(np.isfinite(x).all()),
                          "extract_ms": ex, "preproc_ms": pre, "raw": raw}))
    if a.mode == "pcap":
        n = PcapSource(a.pcap_file, show).run()
        print(f"[EXTRACTOR] pcap_packets={n}")
    elif a.mode == "replay":
        path = a.replay_file
        if path is None:
            path = str(HERE / "synthetic_replay.npy")
            np.save(path, make_synthetic_prepared(int(a.pps * a.seconds)))
        ReplaySource(path, a.pps).run(show)
    elif a.mode == "tap":
        cap = SocketTap(show, a.tap_port, a.target_port)
        cap.start(); time.sleep(a.seconds); cap.stop()
    else:
        cap = LiveCapture(show)
        cap.start()
        time.sleep(a.seconds)
        cap.stop()
    print(f"[EXTRACTOR] emitted {count[0]} flows")
