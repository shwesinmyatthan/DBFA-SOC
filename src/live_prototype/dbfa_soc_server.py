#!/usr/bin/env python3
"""Terminal 2 - Tier-2 DBFA-SOC-Full server with TCP micro-batch IPC."""

from __future__ import annotations

import os
import sys
import json
import time
import socket
import threading
from pathlib import Path

import numpy as np
import torch
import psutil

HERE = Path(__file__).resolve().parent
SITE = HERE / "site_packages"
if SITE.exists() and str(SITE) not in sys.path:
    sys.path.insert(0, str(SITE))
ROOT = HERE / "CICIDS2017 Model" / "DBFA_CICIDS2017_Main_Brain_Deployment"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import inference_example as ie  # noqa: E402
from dbfa_tier1 import CLASS_NAMES, verify_manifest, probabilities, apply_fit  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "4")
torch.set_num_threads(4)

SOC_HOST, SOC_PORT = "127.0.0.1", 9100
CTRL_HOST, CTRL_PORT = "127.0.0.1", 9101
LOG = HERE / "logs" / "soc_alerts.jsonl"
LOG.parent.mkdir(parents=True, exist_ok=True)


class SOCFull:
    def __init__(self):
        t0 = time.perf_counter()
        self.card = ie.json_file(ROOT / "model_card_and_sha256.json")
        self.align = ie.json_file(ROOT / "tier2_dbfa_soc/soc_alignment_and_weights.json")
        self.knots = np.load(ROOT / "tier1_dbfa_edge/qple16_knots.npy", allow_pickle=False)
        self.edge_scores, self.expert_scores, self.gates = [], [], []
        models = ROOT / "tier2_dbfa_soc/experts"
        import lightgbm, xgboost, catboost
        for s in self.card["seeds"]:
            st = torch.load(ROOT / f"tier1_dbfa_edge/dbfa_edge_seed{s}.pt",
                            map_location="cpu", weights_only=True)
            net = ie.DBFAEdge(self.knots).eval(); net.load_state_dict(st)
            off = self.align["natural_prior_offsets"][str(s)]
            self.edge_scores.append((net, off["DBFA-Edge"]))

            lgb = lightgbm.Booster(model_file=str(models / f"lightgbm_seed{s}.txt"))
            xgb = xgboost.Booster(); xgb.load_model(str(models / f"xgboost_seed{s}.ubj"))
            xgb.set_param({"device": "cpu", "nthread": 4})
            cat = catboost.CatBoostClassifier(); cat.load_model(str(models / f"catboost_seed{s}.cbm"))
            self.expert_scores.append((lgb, xgb, cat, off))

            gs = torch.load(ROOT / f"tier2_dbfa_soc/soc_flowgate_seed{s}.pt",
                            map_location="cpu", weights_only=True)
            gate = ie.FlowGate(gs["alpha"]); gate.load_state_dict(gs)
            self.gates.append(gate.eval())
        self.catalog = ie.json_file(ROOT / "tier2_dbfa_soc/soc_calibrators.json")["DBFA-SOC-Full"]
        self.load_ms = (time.perf_counter() - t0) * 1000

    def score(self, values, mode="A"):
        import xgboost  # local import; module is installed in local site_packages
        t0 = time.perf_counter()
        v = np.ascontiguousarray(values, dtype=np.float32)
        scores = []
        for (net, off), (lgb, xgb, cat, offs), gate in zip(
                self.edge_scores, self.expert_scores, self.gates):
            with torch.inference_mode():
                z = net(torch.as_tensor(v)).cpu().numpy()
            z = z + off
            lg = lgb.predict(v, raw_score=True, num_threads=4) + offs["LightGBM"]
            xg = xgb.predict(xgboost.DMatrix(v, nthread=4), output_margin=True) + offs["XGBoost"]
            cb = cat.predict(v, prediction_type="RawFormulaVal", thread_count=4) + offs["CatBoost"]
            aligned = np.stack([z, lg, xg, cb], axis=1)
            aligned = aligned / np.asarray(self.align["temperatures"])[None, :, None]
            mx = aligned.max(axis=2, keepdims=True)
            aligned = aligned - mx - np.log(np.exp(aligned - mx).sum(2, keepdims=True))
            av = torch.as_tensor(np.ascontiguousarray(aligned.astype(np.float32)))
            with torch.inference_mode():
                fused = gate(av).cpu().numpy()
                w = gate(av, weights=True).cpu().numpy()
            scores.append((fused, w))
        fused = np.mean([s[0] for s in scores], axis=0, dtype=np.float64)
        weights = np.mean([s[1] for s in scores], axis=0)
        fit = self.catalog["Mode A (@0.25% FPR)" if mode == "A"
                           else "Mode B (High-Recall @0.25% FPR)"]
        probs = probabilities(apply_fit(fused, fit))
        return {"probs": probs, "pred": probs.argmax(1),
                "confidence": probs.max(1),
                "gate_weights": weights.mean(axis=2) if weights.ndim == 3 else weights,
                "infer_ms": (time.perf_counter() - t0) * 1000}


SOC = None
MODE = {"value": "A"}
LOCK = threading.Lock()


def dashboard(rec):
    print(f"[SOC] mode={rec['mode']} flow={rec['flow_id']} pred={rec['pred_class']:<26s} "
          f"conf={rec['confidence']:.4f} gate={[round(float(v),4) for v in rec['flowgate_weights'].values()]} "
          f"infer={rec['soc_infer_ms']:.2f}ms edge={rec['edge_infer_ms']:.2f}ms "
          f"queue={rec['queue_wait_ms']:.2f}ms e2e={rec['true_e2e_ms']:.2f}ms", flush=True)


def handle_batch(conn):
    try:
        buf = ""
        while True:
            data = conn.recv(65536)
            if not data:
                break
            buf += data.decode("utf-8", "replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if not line.strip():
                    continue
                msg = json.loads(line)
                t_soc_recv_ns = time.monotonic_ns()
                vals = np.asarray(msg["flows"], dtype=np.float32)
                ids = msg.get("flow_ids", [f"flow-{i}" for i in range(len(vals))])
                timings = msg.get("timings", [])
                with LOCK:
                    mode = MODE["value"]
                out = SOC.score(vals, mode)
                t_soc_done_ns = time.monotonic_ns()
                now = time.time()
                results = []
                for i in range(len(vals)):
                    tm = timings[i] if i < len(timings) else {}
                    t0 = int(tm.get("t_ingest_ns", t_soc_recv_ns))
                    t1 = int(tm.get("t_edge_done_ns", t_soc_recv_ns))
                    t2 = int(tm.get("t_enqueue_ns", t_soc_recv_ns))
                    t3 = int(tm.get("t_ipc_send_ns", t_soc_recv_ns))
                    t4, t5 = int(t_soc_recv_ns), int(t_soc_done_ns)
                    rec = {
                        "flow_id": ids[i], "mode": mode,
                        "pred_class": CLASS_NAMES[int(out["pred"][i])],
                        "pred_index": int(out["pred"][i]),
                        "confidence": float(out["confidence"][i]),
                        "probs": [float(v) for v in out["probs"][i]],
                        "flowgate_weights": {k: float(v) for k, v in zip(
                            SOC.align["expert_order"], out["gate_weights"][i])},
                        "soc_infer_ms": (t5 - t4) / 1e6,
                        "e2e_ms": float(now - msg.get("sent_at", now)) * 1000,
                        "extract_ms": float(msg.get("extract_ms", 0.0)),
                        "preproc_ms": float(msg.get("preproc_ms", 0.0)),
                        "edge_infer_ms": (t1 - t0) / 1e6,
                        "queue_wait_ms": (t3 - t2) / 1e6,
                        "ipc_tx_ms": (t4 - t3) / 1e6,
                        "true_e2e_ms": (t5 - t0) / 1e6,
                        "ipc_queue_ms": float(msg.get("ipc_queue_ms", 0.0)),
                    }
                    results.append(rec)
                    with LOG.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, allow_nan=False) + "\n")
                    dashboard(rec)
                conn.sendall((json.dumps({"results": results}) + "\n").encode())
    except Exception as e:
        import traceback
        print("[SOC-ERROR] " + traceback.format_exc(), flush=True)
        conn.sendall((json.dumps({"error": str(e)}) + "\n").encode())
    finally:
        conn.close()


def control_server():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((CTRL_HOST, CTRL_PORT)); s.listen(8)
    print(f"[SOC] control endpoint {CTRL_HOST}:{CTRL_PORT}", flush=True)
    while True:
        c, _ = s.accept()
        try:
            cmd = c.recv(1024).decode().strip()
            if cmd.startswith("POST /mode"):
                new = cmd.split()[-1].upper()
                if new in ("A", "B"):
                    with LOCK:
                        old = MODE["value"]; MODE["value"] = new
                    print(f"[SOC] HOT-SWAP {old} -> {new} (no reload, no retrain)", flush=True)
                    c.sendall((new + "\n").encode())
                else:
                    c.sendall(b"ERR\n")
            else:
                c.sendall((MODE["value"] + "\n").encode())
        finally:
            c.close()


def main():
    global SOC
    t0 = time.perf_counter()
    ok, total = verify_manifest()
    if ok != total:
        raise RuntimeError("frozen manifest verification failed")
    SOC = SOCFull()
    rss = psutil.Process().memory_info().rss / 1024**2
    print(f"[SOC-BOOT] {ok}/{total} SHA-256 VERIFIED | RSS={rss:.1f} MiB | "
          f"Cold-start={(time.perf_counter()-t0)*1000:.1f} ms", flush=True)
    threading.Thread(target=control_server, daemon=True).start()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((SOC_HOST, SOC_PORT)); s.listen(32)
    print(f"[SOC] micro-batch IPC listening {SOC_HOST}:{SOC_PORT}", flush=True)
    while True:
        c, _ = s.accept()
        threading.Thread(target=handle_batch, args=(c,), daemon=True).start()


if __name__ == "__main__":
    main()
