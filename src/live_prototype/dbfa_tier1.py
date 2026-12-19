#!/usr/bin/env python3
"""Corrected Tier-1 Edge inference wrapper (Step 0 logits fix)."""

from __future__ import annotations

import os
import sys
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SITE = HERE / "site_packages"
if SITE.exists() and str(SITE) not in sys.path:
    sys.path.insert(0, str(SITE))
ROOT = HERE / "CICIDS2017 Model" / "DBFA_CICIDS2017_Main_Brain_Deployment"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import inference_example as ie  # noqa: E402

CLASS_NAMES = ie.json_file(ROOT / "model_card_and_sha256.json")["class_names"]
ENCODING = json.loads((HERE / "frozen_v4_prep_audit.json").read_text(encoding="utf-8"))
FEATURE_NAMES = ENCODING["features"]


def verify_manifest():
    card = ie.json_file(ROOT / "model_card_and_sha256.json")
    rows = []
    for name, expected in card["sha256"].items():
        p = ROOT / name
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
        rows.append((got == expected, name))
    return sum(ok for ok, _ in rows), len(rows)


def probabilities(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def apply_fit(raw, fit):
    if fit["kind"] == "a":
        return (raw + np.asarray(fit["bias"], np.float64)) / float(fit["temperature"])
    return raw / float(fit["temperature"]) + np.asarray(fit["bias"], np.float64)


class EdgeTier1:
    """Single-loaded FP16-converted Edge model with in-memory Mode A/B switching."""

    def __init__(self, fp16=True):
        t0 = time.perf_counter()
        self.seed = 42
        self.knots = np.load(ROOT / "tier1_dbfa_edge/qple16_knots.npy", allow_pickle=False)
        suffix = "_fp16" if fp16 else ""
        state = torch.load(ROOT / f"tier1_dbfa_edge/dbfa_edge_seed{self.seed}{suffix}.pt",
                           map_location="cpu", weights_only=True)
        state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
        self.net = ie.DBFAEdge(self.knots).eval()
        self.net.load_state_dict(state)
        align = ie.json_file(ROOT / "tier2_dbfa_soc/soc_alignment_and_weights.json")
        self.offset = np.asarray(
            align["natural_prior_offsets"][str(self.seed)]["DBFA-Edge"], dtype=np.float64)
        self.catalog = ie.json_file(ROOT / "tier1_dbfa_edge/edge_calibrators.json")
        self.key = f"DBFA-Edge__{self.seed}"
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.mode = "A"

    def predict(self, x60, mode=None):
        """Returns dict with strictly (N,15) logits/probs, attention top-3 and XAI names."""
        mode = self.mode if mode is None else mode
        values = np.ascontiguousarray(x60, dtype=np.float32)
        xv = torch.as_tensor(values)
        with torch.inference_mode():
            details = self.net(xv, details=True)
            # STEP 0 FIX: details logits are (B,8,15); mean over the 8 members
            # reproduces details=False (B,15) exactly.
            logits = details[0].mean(dim=1).cpu().numpy()
            attn = details[2].cpu().numpy()  # (B,60) attention over input features
        raw = logits + self.offset[None, :]
        fits = self.catalog[self.key]
        op_a = "Mode A (@0.25% FPR)"
        op_b = "Mode B (High-Recall @0.25% FPR)"
        pa = probabilities(apply_fit(raw, fits[op_a]))
        pb = probabilities(apply_fit(raw, fits[op_b]))
        probs = pa if mode == "A" else pb
        top = np.argsort(-attn, axis=1)[:, :3]
        return {
            "mode": mode,
            "logits": logits,
            "probs": probs,
            "pred": probs.argmax(axis=1),
            "confidence": probs.max(axis=1),
            "entropy": -(np.clip(probs, 1e-12, None) *
                         np.log(np.clip(probs, 1e-12, None))).sum(axis=1),
            "attention_top3": [{"index": int(j), "name": FEATURE_NAMES[int(j)],
                                "weight": float(attn[i, j])}
                               for i in range(len(values)) for j in top[i]],
        }

    def parity_check(self, n=4, seed=0):
        rng = np.random.default_rng(seed)
        x = np.ascontiguousarray(rng.normal(0, 0.7, (n, 60)), dtype=np.float32)
        xv = torch.as_tensor(x)
        with torch.inference_mode():
            expected = self.net(xv, details=False).cpu().numpy()
        got = self.predict(x)["logits"]
        return float(np.abs(got - expected).max()), expected.shape, got.shape


if __name__ == "__main__":
    ok, total = verify_manifest()
    m = EdgeTier1()
    diff, es, gs = m.parity_check()
    print(f"[EDGE] {ok}/{total} hashes | parity maxdiff={diff:.3e} "
          f"details=False {es} wrapper {gs}")
    r = m.predict(np.zeros((2, 60), np.float32))
    print(f"[EDGE] pred={r['pred'].tolist()} classes={[CLASS_NAMES[i] for i in r['pred']]}")
