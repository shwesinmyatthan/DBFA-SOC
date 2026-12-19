"""Verify SHA-256 integrity of distributed edge weights and manifests."""
import hashlib
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    checked = 0
    frozen = 0
    for name in ("cicids2017_31file_sha256.json", "unsw_31file_sha256.json"):
        card = json.loads((ROOT / "manifests" / name).read_text())
        frozen += len(card.get("sha256", {}))
        for rel, want in card.get("weight_sha256", {}).items():
            p = ROOT / rel
            if not p.exists():
                raise SystemExit("missing weight: " + rel)
            if sha(p) != want:
                raise SystemExit("integrity mismatch: " + rel)
            checked += 1
    print("integrity verified:", checked, "distributed weights")
    print("frozen bundle entries:", frozen)


if __name__ == "__main__":
    main()
