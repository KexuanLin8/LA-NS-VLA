"""Aggregate all SO-101 Zero-Shot OOD real-robot evaluations and generate summary JSON + LaTeX rows."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OOD_DIR = ROOT / "eval_runs_ood"
OUT_JSON = ROOT / "so101_ood_summary.json"

METHODS = [
    ("frozen_vlm", "Frozen-VLM"),
    ("full_ft", "Full-FT"),
    ("standard_lora", "Standard LoRA"),
    ("la_ns_vla", "LA-NS-VLA (Ours)"),
]


def load_counts(suite: str, method: str, task: str) -> tuple[int, int]:
    p = OOD_DIR / suite / method / f"task_{task}" / "trials.json"
    if not p.exists():
        return 0, 0
    rows = json.loads(p.read_text(encoding="utf-8"))
    ok = sum(1 for r in rows if r.get("success"))
    return ok, len(rows)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test for 2x2 table [[a, b], [c, d]] (pure stdlib math.comb)."""
    r1, r2 = a + b, c + d
    c1, n = a + c, a + b + c + d
    if n == 0:
        return 1.0
    denom = math.comb(n, c1)
    p_obs = math.comb(r1, a) * math.comb(r2, c) / denom
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    total = 0.0
    for x in range(lo, hi + 1):
        px = math.comb(r1, x) * math.comb(r2, c1 - x) / denom
        if px <= p_obs + 1e-12:
            total += px
    return min(1.0, total)


def main() -> None:
    summary = {}
    print("=== SO-101 Zero-Shot OOD Real-Robot Summary ===\n")
    print(f"{'Method':<18} | {'Cloth A':<9} | {'Cloth B':<9} | {'Para B':<9} | {'Mean OOD':<14}")
    print("-" * 70)

    for key, label in METHODS:
        ca_ok, ca_n = load_counts("cloth_bg", key, "A")
        cb_ok, cb_n = load_counts("cloth_bg", key, "B")
        pb_ok, pb_n = load_counts("paraphrase", key, "B")
        tot_ok = ca_ok + cb_ok + pb_ok
        tot_n = ca_n + cb_n + pb_n
        mean_pct = 100.0 * tot_ok / tot_n if tot_n > 0 else 0.0
        summary[key] = {
            "label": label,
            "cloth_A": {"ok": ca_ok, "n": ca_n, "sr": round(100.0 * ca_ok / ca_n, 1) if ca_n else None},
            "cloth_B": {"ok": cb_ok, "n": cb_n, "sr": round(100.0 * cb_ok / cb_n, 1) if cb_n else None},
            "paraphrase_B": {"ok": pb_ok, "n": pb_n, "sr": round(100.0 * pb_ok / pb_n, 1) if pb_n else None},
            "total_ok": tot_ok,
            "total_n": tot_n,
            "mean_ood_sr": round(mean_pct, 1),
        }
        print(
            f"{label:<18} | {ca_ok:>2}/{ca_n:<6} | {cb_ok:>2}/{cb_n:<6} | "
            f"{pb_ok:>2}/{pb_n:<6} | {mean_pct:5.1f}% ({tot_ok}/{tot_n})"
        )

    # Compute exact Fisher p-values of LA-NS-VLA vs each baseline on pooled OOD trials
    ns = summary["la_ns_vla"]
    pvals = {}
    if ns["total_n"] > 0:
        print("\n=== Fisher Exact Tests (LA-NS-VLA vs. Baselines, Pooled OOD) ===")
        for key, label in METHODS[:-1]:
            b = summary[key]
            if b["total_n"] > 0:
                pv = fisher_exact_two_sided(
                    ns["total_ok"], ns["total_n"] - ns["total_ok"],
                    b["total_ok"], b["total_n"] - b["total_ok"],
                )
                pvals[key] = pv
                print(f"  LA-NS-VLA vs. {label:<14}: p = {pv:.4g}")

    OUT_JSON.write_text(json.dumps({"methods": summary, "fisher_p_vs_ours": pvals}, indent=2), encoding="utf-8")
    print(f"\nSaved master OOD JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
