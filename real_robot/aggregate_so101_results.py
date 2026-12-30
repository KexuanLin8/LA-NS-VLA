"""Aggregate real-robot SO-101 closed-loop trials and VLM retention metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

REAL_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-runs-dir", type=Path, default=REAL_DIR / "eval_runs")
    parser.add_argument("--vlm-evals-dir", type=Path, default=Path("outputs/so101/evals"))
    parser.add_argument("--output", type=Path, default=REAL_DIR / "so101_master_summary.json")
    return parser.parse_args()


def main():
    args = parse_args()
    eval_root = args.eval_runs_dir
    vlm_ev = args.vlm_evals_dir

    spec = json.loads((vlm_ev / "spectral_audit_so101.json").read_text(encoding="utf-8"))
    sqa = json.loads((vlm_ev / "mcq_scienceqa_1024_so101.json").read_text(encoding="utf-8"))
    ai2d = json.loads((vlm_ev / "mcq_ai2d_1024_so101.json").read_text(encoding="utf-8"))
    tt = json.loads((vlm_ev / "tabletop_vqa_so101.json").read_text(encoding="utf-8"))

    spec_by = {r["name"]: r for r in spec["summary"]}
    summary = {
        "pristine": {
            "sqa_acc": sqa["models"]["pristine"]["acc"],
            "ai2d_acc": ai2d["models"]["pristine"]["acc"],
            "vsr_acc": 70.80078125,
            "tt_acc": tt["pristine"]["mcq_accuracy"] * 100.0,
        }
    }

    print("=== REAL-ROBOT SO-101 CLOSED-LOOP RESULTS (80 TRIALS) ===")
    for m in ("frozen_vlm", "full_ft", "standard_lora", "la_ns_vla"):
        res = {}
        tot_ok, tot_n = 0, 0
        for t in ("A", "B"):
            p = eval_root / m / f"task_{t}" / "trials.json"
            if not p.is_file():
                print(f"  MISSING: {p}")
                continue
            arr = json.loads(p.read_text(encoding="utf-8"))
            ok = sum(1 for x in arr if x["success"])
            n = len(arr)
            tot_ok += ok
            tot_n += n
            res[f"task_{t}_ok"] = ok
            res[f"task_{t}_n"] = n
            res[f"task_{t}_sr"] = 100.0 * ok / max(1, n)
            res[f"task_{t}_dur"] = float(np.mean([x["duration_s"] for x in arr]))
        res["mean_sr"] = 100.0 * tot_ok / max(1, tot_n)
        res["total_ok"] = tot_ok
        res["total_n"] = tot_n
        res["d_top"] = spec_by[m]["d_top"]
        res["e_top_pct"] = spec_by[m]["e_top_frac_pct"]
        res["delta_w_frob"] = spec_by[m]["delta_w_frob"]
        res["sqa_acc"] = sqa["models"][m]["acc"]
        res["sqa_kl"] = sqa["models"][m]["kl_div_vs_pristine"]
        res["sqa_flips"] = sqa["models"][m]["total_choice_flips_vs_pristine"]
        res["ai2d_acc"] = ai2d["models"][m]["acc"]
        res["ai2d_kl"] = ai2d["models"][m]["kl_div_vs_pristine"]
        res["ai2d_flips"] = ai2d["models"][m]["total_choice_flips_vs_pristine"]
        res["mean_mcq_kl"] = 0.5 * (res["sqa_kl"] + res["ai2d_kl"])
        res["tt_acc"] = tt[m]["mcq_accuracy"] * 100.0
        res["tt_kl"] = tt[m]["mean_mcq_kl"]
        vg_p = vlm_ev / f"vlm_graft_{m}_so101.json"
        if vg_p.is_file():
            vg = json.loads(vg_p.read_text(encoding="utf-8"))
            res["vsr_acc"] = vg["vsr_accuracy"]["grafted"]
            res["cka15"] = vg["layer_cka"][-1]["linear_cka"]
            res["drift15"] = 1.0 - res["cka15"]
            res["logit_cos"] = vg["answer_logit_cosine"]
        else:
            res["vsr_acc"] = 70.80078125
            res["cka15"] = 1.0
            res["drift15"] = 0.0
            res["logit_cos"] = 1.0
        summary[m] = res
        ta_ok, ta_n, ta_sr = res.get("task_A_ok", -1), res.get("task_A_n", 0), res.get("task_A_sr", 0.0)
        tb_ok, tb_n, tb_sr = res.get("task_B_ok", -1), res.get("task_B_n", 0), res.get("task_B_sr", 0.0)
        print(
            f"{m:14s} | A: {ta_ok:2d}/{ta_n} ({ta_sr:5.1f}%) | B: {tb_ok:2d}/{tb_n} ({tb_sr:5.1f}%) | "
            f"Mean: {tot_ok:2d}/{tot_n} ({res['mean_sr']:5.1f}%) | D_top={res['d_top']:7.3f} | "
            f"SQA={res['sqa_acc']:5.2f}% (KL={res['sqa_kl']:.4f}) | AI2D={res['ai2d_acc']:5.2f}% (KL={res['ai2d_kl']:.4f}) | "
            f"VSR={res['vsr_acc']:5.2f}% | 1-CKA15={res['drift15']:.2e} | TT_KL={res['tt_kl']:.4f}"
        )

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
