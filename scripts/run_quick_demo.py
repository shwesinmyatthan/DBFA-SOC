"""One-command CPU verification of four core findings."""
import sys
import json
import time
from pathlib import Path

try:
    import numpy as np
    import scipy
    import torch
except ImportError:
    print("Fix: pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-demo.txt or bash scripts/run_quick_demo.sh")
    raise SystemExit(1)


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from dbfa_edge import DBFAEdge
from unsw_edge import UNSWEdge
from beta_binomial_comparator import cicids2017, unsw
from flood_saturation import cicids_b256, cicids_q64, unsw_q256

torch.set_num_threads(4)


def run_edge(name, cls, size):
    ckpt = ROOT / "weights_edge_fp16" / name
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    knots = np.linspace(-3.0, 3.0, 17).astype(np.float32)[None, :].repeat(size, axis=0)
    net = cls(knots).eval()
    fixed = {}
    for k, v in state.items():
        fixed[k] = v.float() if v.is_floating_point() else v
    net.load_state_dict(fixed)
    x = torch.as_tensor(np.random.default_rng(7).normal(size=(256, size)).astype(np.float32))
    t0 = time.perf_counter()
    with torch.inference_mode():
        detail = net(x, details=True)
    out, attn = detail[0], detail[2]
    dt = time.perf_counter() - t0
    top = torch.argsort(-attn[0])[:3].tolist()
    print("edge", name, "bytes", ckpt.stat().st_size,
          "throughput_fps", round(256 / dt), "latency_ms", round(dt / 256 * 1000, 4),
          "top3", [int(i) for i in top])


def main():
    for name, cls, size in (("cicids2017_dbfa_edge_fp16.pt", DBFAEdge, 60),
                            ("unsw_dbfa_edge_fp16.pt", UNSWEdge, 80)):
        if (ROOT / "weights_edge_fp16" / name).exists():
            run_edge(name, cls, size)
    print("beta_binomial cicids_0.25pct", f"{cicids2017()*100:.4f}%")
    print("beta_binomial unsw_0.50pct", f"{unsw()*100:.4f}%")
    print("flood_knee cicids_b256", f"{cicids_b256():.2f}%",
          "cicids_q64", f"{cicids_q64():.2f}%", "unsw_q256", f"{unsw_q256():.2f}%")
    flood = json.loads((ROOT / "results_frozen" / "escalation_flood_summary.json").read_text())
    print("silent_drops failsafe", flood["failsafe_silent_drop_pct"],
          "legacy_cicids", flood["legacy_silent_drop_pct_cicids"],
          "legacy_unsw", flood["legacy_silent_drop_pct_unsw"])
    cascade = json.loads((ROOT / "results_frozen" / "locked_cascade_holdout_summary.json").read_text())
    dedup = json.loads((ROOT / "results_frozen" / "dedup_provenance_summary.json").read_text())
    print("cascade esc", cascade["escalation_rate_pct"],
          "fprA", cascade["mode_a_benign_fpr_pct"], "fprB", cascade["mode_b_benign_fpr_pct"],
          "f1", cascade["macro_f1_pct"], "misses", cascade["silent_missed_attacks"])
    print("dedup unsw", dedup["unsw_overlap_pct"], "cicids", dedup["cicids2017_overlap_pct"])


if __name__ == "__main__":
    main()
