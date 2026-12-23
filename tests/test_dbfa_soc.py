"""Core reproducibility invariants for the DBFA-SOC release."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from dbfa_edge import DBFAEdge
from unsw_edge import UNSWEdge
from beta_binomial_comparator import cicids2017, unsw
from flood_saturation import cicids_b256, cicids_q64, unsw_q256


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_checkpoint(cls, name, size):
    p = ROOT / "weights_edge_fp16" / name
    state = torch.load(p, map_location="cpu", weights_only=True)
    knots = np.linspace(-3.0, 3.0, 17, dtype=np.float32)[None, :].repeat(size, axis=0)
    net = cls(knots).eval()
    fixed = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    net.load_state_dict(fixed)
    return net


def test_manifest_sha256_integrity():
    total = 0
    checked = 0
    for name in ("cicids2017_31file_sha256.json", "unsw_31file_sha256.json"):
        card = json.loads((ROOT / "manifests" / name).read_text())
        total += len(card.get("sha256", {}))
        for rel, want in card.get("weight_sha256", {}).items():
            assert sha(ROOT / rel) == want
            checked += 1
    assert checked == 2 and total == 62


def test_edge_fp16_forward_pass_and_attention():
    x = torch.as_tensor(np.random.default_rng(7).normal(size=(256, 60)).astype(np.float32))
    net = load_checkpoint(DBFAEdge, "cicids2017_dbfa_edge_fp16.pt", 60)
    with torch.inference_mode():
        detail = net(x, details=True)
    assert detail[0].shape == (256, 8, 15)
    assert torch.isfinite(detail[0].mean(dim=1)).all()
    assert torch.allclose(detail[2].sum(dim=-1), torch.ones(256), atol=1e-5)

    xu = torch.as_tensor(np.random.default_rng(8).normal(size=(256, 80)).astype(np.float32))
    netu = load_checkpoint(UNSWEdge, "unsw_dbfa_edge_fp16.pt", 80)
    with torch.inference_mode():
        du = netu(xu, details=True)
    assert du[0].shape[0] == 256 and du[0].shape[-1] == 10
    assert torch.isfinite(du[0].mean(dim=1)).all()
    assert torch.allclose(du[2].sum(dim=-1), torch.ones(256), atol=1e-5)


def test_beta_binomial_overshoot_formula():
    assert abs(cicids2017() * 100 - 0.7429) < 1e-4
    assert abs(unsw() * 100 - 6.2074) < 1e-4


def test_flood_saturation_knee_eq5():
    assert abs(cicids_b256() - 15.38) < 1e-4
    assert abs(cicids_q64() - 11.31) < 1e-4
    assert abs(unsw_q256() - 9.67) < 1e-4


def test_sensor_default_tau_e():
    tree = ast.parse((ROOT / "src" / "live_prototype" / "dbfa_edge_sensor.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "TAU_E":
                    assert abs(float(ast.literal_eval(node.value)) - 0.003715) < 1e-9
                    return
    raise AssertionError("TAU_E assignment not found")
