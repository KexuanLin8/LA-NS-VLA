<div align="center">

# LA-NS-VLA: Spectral Null-Space Isolation for Vision-Language-Action Adaptation

**Preventing Embodied Semantic Amnesia via Scale-Invariant Forward-Projected LoRA**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)
[![Backbones](https://img.shields.io/badge/Backbones-SmolVLA%20%7C%20%CF%800.5%20(3B)-6f42c1?style=flat-square)](#quick-start)
[![Hardware](https://img.shields.io/badge/Real%20Robot-SO--101%20(29.8%20Hz)-0969da?style=flat-square)](#physical-so-101-deployment)

[Overview](#overview) • [Demo Video](#demo-video) • [Highlights](#key-results) • [Installation](#installation) • [Quick Start](#quick-start) • [Real Robot (SO-101)](#physical-so-101-deployment) • [Citation](#citation)

</div>

---

## Demo Video

<div align="center">
  <a href="assets/demo.mp4" title="Watch the full narrated demo video (2m 51s, 1080p)">
    <img src="assets/demo_preview.gif" alt="LA-NS-VLA Physical SO-101 Closed-Loop Demo Preview" width="88%" />
  </a>
  <br />
  <sub>
    <b>Click the preview above</b> to watch the full narrated 2m 51s HD demo (simulation + 3B &pi;<sub>0.5</sub> + physical 6-DoF SO-101):
    <a href="assets/demo.mp4"><code>assets/demo.mp4</code></a>
  </sub>
</div>

---

## Overview

Adapting pretrained Vision-Language Models (VLMs) into dual-system Vision-Language-Action (VLA) policies enables language-conditioned robotic control, yet fine-tuning on narrow visuomotor trajectories induces **embodied semantic amnesia**—overwriting multimodal reasoning, visual grounding, and open-vocabulary VQA capabilities.

**LA-NS-VLA** (*Layer-Adaptive Null-Space VLA*) resolves this stability–plasticity tension in three lightweight steps:

1. **One-Time Offline Scale-Invariant Spectral Calibration** — Streams forward-only multimodal activations over a small calibration corpus, computes FP64 per-layer activation covariances $C_{\mathrm{vlm}}^{(l)}$, and builds compact low-rank Woodbury factors $V_{k_l}^{(l)} \in \mathbb{R}^{d_{\mathrm{in}} \times k_l}$ using mean-eigenvalue normalization ($\lambda_l = \tau_0 s_l \bar{\sigma}_l$) that automatically adapts to multi-order cross-layer eigenvalue disparities.
2. **Optimizer-Independent Forward Reparameterization** — Embeds the soft Tikhonov null-space projector $\widehat{P}_{\lambda_l} = I - V_{k_l}^{(l)} (V_{k_l}^{(l)})^\top$ directly inside the forward pass of each LoRA adapter:

$$W_{\mathrm{eff}}^{(l)} = W_0^{(l)} + \frac{\alpha}{r}\, B^{(l)}\, A^{(l)}\,\widehat{P}_{\lambda_l}$$

   Because projection happens on the weight path before every linear map, spectral isolation holds identically under adaptive optimizers such as AdamW without modifying the optimizer state or Action Expert.
3. **Zero-Overhead Linear Deployment** — After training, the projected update folds linearly into $W_0^{(l)}$ ($W_{\mathrm{merged}}^{(l)} = W_0^{(l)} + \frac{\alpha}{r} B^{(l)} A^{(l)} \widehat{P}_{\lambda_l}$), introducing **0 extra parameters** and **0 ms inference latency**.

<p align="center">
  <img src="assets/overview.png" alt="LA-NS-VLA Framework Overview" width="100%" />
</p>

---

## Key Results

### 1. SmolVLA (0.45B) — LIBERO-Spatial & 60k-Step Continual Adaptation

Across single-suite LIBERO-Spatial (300 rollouts/checkpoint), 3-seed stability (900 rollouts/method), and 60k-step sequential 3-suite continual adaptation (`Spatial → Object → Goal`), LA-NS-VLA matches or outperforms Standard LoRA in manipulation while cutting principal-subspace intrusion ($D_{\mathrm{top}}$) by **42×–50×** and preserving held-out ScienceQA, AI2D, and VSR accuracy.

| Method (SmolVLA 0.45B) | LIBERO-Spatial SR (%) | ScienceQA@1024 (%) | AI2D@1024 (%) | Mean MCQ KL ↓ | $D_{\mathrm{top}}$ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pristine SmolVLM2 | — | 82.03 | 85.45 | 0.0000 | 0.000 |
| Frozen-VLM | 51.0 | 82.03 | 85.45 | 0.0000 | 0.000 |
| Full-FT (206.6M VLM) | 71.0 ± 5.1 | 61.52 | 65.92 | 0.5714 | 775.26 |
| Standard LoRA ($r=16$) | 68.3 ± 5.2 | 79.30 | 83.79 | 0.0348 | 58.42 |
| InfLoRA | 68.7 ± 5.2 | 79.10 | 83.69 | 0.0484 | — |
| LoRA-Null | **71.3 ± 5.1** | 78.61 | 83.01 | 0.0906 | 270.63 |
| **LA-NS-VLA (Ours)** | **70.0 ± 5.2** | **81.35** | **84.47** | **0.0119** | **1.166 (50×↓)** |

| 60k Continual LIBERO (Spatial → Object → Goal) | Mean SR (900 rollouts) | Final AI2D (%) | Final MCQ KL ↓ | $D_{\mathrm{top}}$ ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Standard LoRA ($r=16$) | 71.22% | 83.01 | 0.0789 | 133.4 |
| **LA-NS-VLA (Ours)** | **73.44% (+2.2 pp)** | **84.38** | **0.0250 (3.2×↓)** | **3.16 (42.2×↓)** |

<p align="center">
  <img src="assets/smolvla_pareto.png" alt="SmolVLA Manipulation vs VLM Retention Pareto Frontier" width="96%" />
</p>

---

### 2. Scaling to 3B $\pi_{0.5}$ (PaliGemma-3B)

Applied to all 126 text-decoder projections of 3B $\pi_{0.5}$ on a single 24 GB GPU, LA-NS-VLA reduces top-layer representation drift ($1 - \mathrm{CKA}_{17}$) by **51.4×** relative to Standard LoRA and lifts native PaliGemma VQAv2 answer agreement by **+16.6 pp**.

| Method (3B $\pi_{0.5}$, 15k Steps) | Layer-17 Drift ($1-\mathrm{CKA}_{17}$) ↓ | Native VQAv2 Agree (%) ↑ | VQAv2 First-Token KL ↓ | LIBERO-Spatial SR (%) |
| :--- | :---: | :---: | :---: | :---: |
| Official Full-FT ($\pi_{0.5}$) | 9.95 × 10⁻¹ | 0.00 | 9.9807 | — |
| Standard LoRA ($r=16$) | 8.85 × 10⁻³ | 60.94 | 0.0802 | 59.3 ± 5.5 |
| **LA-NS-VLA (Ours)** | **1.72 × 10⁻⁴ (51.4×↓)** | **77.54 (+16.6 pp)** | **0.0118 (6.8×↓)** | 54.0 ± 5.6 |

<p align="center">
  <img src="assets/pi05_scaling.png" alt="3B pi0.5 Layerwise CKA Drift and Pareto Frontier" width="96%" />
</p>

---

### 3. Physical 6-DoF SO-101 Real-Robot Validation

Deployed locally on an **RTX 4060 (8 GB) laptop GPU** with an asynchronous 29.8 Hz flow-matching control pipeline and zero-phase trajectory smoothing ($|\Delta^2 q|: 1.01^\circ \to 0.023^\circ$), LA-NS-VLA achieves **90.0%** closed-loop manipulation success across 80 physical rollouts (+25 pp over Standard LoRA) while preserving live tabletop VQA grounding and compressing $D_{\mathrm{top}}$ by **3,909×**.

| Method (Physical SO-101, 80 Rollouts) | Task A: Banana → Plate | Task B: Red Block → Box | Mean SR (%) ↑ | Desk VQA KL ↓ | $D_{\mathrm{top}}$ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen-VLM | 8 / 10 | 2 / 10 | 50.0% | 0.0000 | 0.000 |
| Full-FT | 8 / 10 | 4 / 10 | 60.0% | 0.1263 | 204.48 |
| Standard LoRA ($r=16$) | 10 / 10 | 3 / 10 | 65.0% | 0.0211 | 23.45 |
| **LA-NS-VLA (Ours)** | **10 / 10** | **8 / 10** | **90.0% (+25 pp)** | **0.0020 (10.6×↓)** | **0.006 (3,909×↓)** |

<p align="center">
  <img src="assets/so101_rollouts.png" alt="Physical SO-101 Dual-Camera Closed-Loop Rollouts" width="98%" />
</p>

<p align="center">
  <img src="assets/so101_results.png" alt="Physical SO-101 Quantitative Results and Jitter Reduction" width="94%" />
</p>

---

## Installation

### 1. Clone and install core dependencies

```bash
git clone https://github.com/KexuanLin8/LA-NS-VLA.git
cd LA-NS-VLA

conda create -n la-ns-vla python=3.11 -y
conda activate la-ns-vla

pip install -r requirements.txt
```

### 2. Install LeRobot and LIBERO (for VLA training & simulation)

```bash
pip install "lerobot[smolvla,libero]"
```

### 3. Verify the installation with unit tests

```bash
pytest -q
```

All 8 test suites verify spectral calibration, scale-invariant damping, forward-projected `NSLoRALinear` AdamW invariance, exact zero-overhead linear merging, and linear CKA diagnostics on CPU in a few seconds.

---

## Minimal Python API

Drop LA-NS-VLA into any PyTorch VLM or VLA backbone in a few lines:

```python
import torch
from ns_vla import (
    StreamingCovarianceCollector,
    compute_layerwise_lambdas,
    compute_spectral_factors,
    inject_ns_lora,
    merge_ns_lora,
)

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# 1. One-time offline FP64 activation covariance calibration (forward-only)
with torch.no_grad(), StreamingCovarianceCollector(vlm, TARGET_SUFFIXES) as collector:
    for batch in calibration_loader:
        collector.set_attention_mask(batch["attention_mask"])
        vlm(**batch)
    covariances = collector.get_covariances()

spectral_factors = compute_spectral_factors(covariances, top_k=512)
lambda_map = compute_layerwise_lambdas(
    spectral_factors,
    base_lambda=0.05,
    mode="adaptive",
    scale_mode="mean_eig",
)

# 2. Inject forward-projected NS-LoRA adapters into target projections
inject_ns_lora(
    policy,
    target_suffixes=TARGET_SUFFIXES,
    r=16,
    alpha=32.0,
    spectral_factors=spectral_factors,
    lambda_map=lambda_map,
    mode="soft",
    energy_threshold=0.95,
)

# ... train policy with standard AdamW ...

# 3. Fold adapters linearly into base weights (0 extra params, 0 ms latency)
merge_ns_lora(policy)
```

---

## Quick Start

### SmolVLA (0.45B) on LIBERO-Spatial

Run the complete calibration → training → VLM retention evaluation pipeline:

```bash
bash scripts/run_smolvla_libero.sh
```

Or invoke each stage directly:

```bash
# 1. Offline spectral calibration (forward-only, cached once per backbone)
python scripts/calibrate_smolvla.py \
  --dataset HuggingFaceM4/the_cauldron \
  --dataset-config vsr \
  --num-samples 512 \
  --top-k 512 \
  --output outputs/calibration/smolvlm_cov_vsr_k512.pt

# 2. Train LA-NS-VLA (arm=ns_lora) and export merged LeRobot checkpoint
python scripts/train_smolvla_nsvla.py \
  --arm ns_lora \
  --pretrained-policy lerobot/smolvla_base \
  --dataset-repo-id lerobot/libero_spatial_image \
  --calibration-path outputs/calibration/smolvlm_cov_vsr_k512.pt \
  --projector-mode soft \
  --lambda-scale-mode mean_eig \
  --lambda-mode adaptive \
  --lambda-base 0.05 \
  --energy-threshold 0.95 \
  --lora-r 16 --lora-alpha 32.0 \
  --steps 20000 --batch-size 16 --lr 1e-4 --bf16 \
  --output-dir outputs/smolvla_libero_spatial/la_ns_vla

# 3. Evaluate grafted VLM retention & spectral intrusion (D_top)
python scripts/eval_vlm_graft.py \
  --checkpoint outputs/smolvla_libero_spatial/la_ns_vla/final/merged_policy \
  --num-samples 256 --eval-vsr-samples 1024 --vsr-offset 512 \
  --output-json outputs/smolvla_libero_spatial/evals/vlm_graft.json
```

Supported `--arm` baselines in `scripts/train_smolvla_nsvla.py`: `ns_lora`, `standard_lora`, `frozen_vlm`, `full_ft`, `grad_decay`, `grad_proj`, `post_adamw`, `random_subspace`, `inflora`, `lora_null`, `lora_null_svd`.

### 3B $\pi_{0.5}$ (PaliGemma-3B) on LIBERO-Spatial (Single 24 GB GPU)

```bash
bash scripts/run_pi05_libero.sh
```

Reference hyperparameter presets are provided in [`configs/smolvla_libero_spatial.yaml`](configs/smolvla_libero_spatial.yaml) and [`configs/pi05_libero_spatial.yaml`](configs/pi05_libero_spatial.yaml).

---

## Physical SO-101 Deployment

The [`real_robot/`](real_robot/) directory provides the complete pipeline for leader–follower teleoperation, dataset capture, training, and asynchronous 29.8 Hz closed-loop inference on a physical 6-DoF **SO-101** robot arm with dual cameras (overhead desk + wrist).

```bash
# 1. Verify Feetech servo buses and dual USB cameras
python real_robot/check_hardware.py

# 2. Live teleoperation preview & save HOME pose (press H)
python real_robot/teleop_preview.py

# 3. Record demonstrations & convert to LeRobot dataset format
python real_robot/record_dataset.py
python real_robot/build_lerobot_dataset.py

# 4. Train all 4 matched regimes (LA-NS-VLA, LoRA, Full-FT, Frozen-VLM) + tabletop VQA
DATASET_ROOT=./data/so101_dual_task CAL_PATH=./outputs/calibration/smolvlm_cov_vqav2_k512.pt \
  bash real_robot/train_so101.sh

# 5. Asynchronous 29.8 Hz closed-loop deployment on local GPU
python real_robot/eval_so101_policy.py \
  --checkpoint outputs/so101/la_ns_vla/final/merged_policy \
  --task A --trials 10
```

Additional real-robot evaluation utilities:
- `real_robot/run_ood_eval.py` — Zero-shot visual background shift and instruction paraphrase evaluation.
- `real_robot/eval_tabletop_vqa.py` — Live VQA accuracy and KL divergence directly on captured SO-101 desk camera frames.
- `real_robot/aggregate_so101_results.py` & `real_robot/aggregate_so101_ood.py` — Trial aggregation and Fisher exact significance tests.

---

## Repository Structure

```text
LA-NS-VLA/
├── assets/                          # Architecture diagrams, result plots & narrated demo video
│   ├── demo.mp4                     # Full narrated 2m 51s HD demo video
│   ├── demo_preview.gif             # Looping SO-101 real-robot preview
│   ├── overview.png                 # End-to-end LA-NS-VLA framework overview
│   ├── smolvla_pareto.png           # SmolVLA LIBERO-Spatial vs. VLM retention Pareto frontier
│   ├── pi05_scaling.png             # 3B pi_0.5 layerwise CKA drift & Pareto frontier
│   ├── so101_rollouts.png           # Physical SO-101 dual-camera rollout filmstrips
│   └── so101_results.png            # Physical SO-101 success rates & trajectory smoothing
├── configs/                         # Reference YAML configs for SmolVLA and 3B pi_0.5
├── ns_vla/                          # Core PyTorch library (zero external VLA dependencies)
│   ├── projector.py                 # FP64 streaming covariance, adaptive damping & Woodbury factors
│   ├── ns_lora.py                   # Forward-projected NSLoRALinear, injection & zero-overhead merge
│   └── diagnostics.py               # Linear CKA, RMS representation drift & attention entropy
├── scripts/                         # Calibration, training, evaluation & spectral analysis CLIs
│   ├── calibrate_smolvla.py         # SmolVLA (0.45B) offline spectral calibration
│   ├── calibrate_pi05.py            # pi_0.5 (PaliGemma-3B) offline spectral calibration
│   ├── train_smolvla_nsvla.py       # SmolVLA training across LA-NS-VLA & 10 baselines
│   ├── train_pi05_nsvla.py          # 3B pi_0.5 training (BF16 + gradient checkpointing)
│   ├── eval_vlm_graft.py            # SmolVLM2 decoder grafting (VSR, VQAv2, Linear CKA)
│   ├── eval_cauldron_mcq.py         # Disjoint 4-way MCQ evaluation (ScienceQA, AI2D, McNemar)
│   ├── eval_pi05_vlm.py             # 5-fold Linear CKA & VSR evaluation for 3B pi_0.5
│   ├── eval_pi05_native_vqa.py      # Native PaliGemma VQAv2 generation & first-token KL
│   ├── eval_causal_spectral_perturbation.py  # Controlled spectral perturbation experiments
│   ├── eval_libero_lang_ood.py      # LIBERO instruction paraphrase OOD evaluation
│   ├── analyze_gradient_subspace.py # Action-gradient overlap with VLM principal subspaces
│   ├── audit_weight_update_spectrum.py       # Parameter-space D_top spectral intrusion audit
│   ├── merge_posthoc_baselines.py   # Post-hoc Model Soups, SLERP & SVD Task-Vector baselines
│   ├── run_smolvla_libero.sh        # End-to-end SmolVLA LIBERO launcher
│   └── run_pi05_libero.sh           # End-to-end 3B pi_0.5 LIBERO launcher
├── real_robot/                      # Physical 6-DoF SO-101 teleop, recording, training & eval
├── tests/                           # Unit test suite (pytest)
├── requirements.txt
├── pytest.ini
└── LICENSE
```

---

## Citation

If you find **LA-NS-VLA** useful in your research or robotics deployment, please cite:

```bibtex
@article{lin2026lansvla,
  title   = {LA-NS-VLA: Spectral Null-Space Isolation for Vision-Language-Action Adaptation},
  author  = {Lin, Kexuan},
  year    = {2026},
  url     = {https://github.com/KexuanLin8/LA-NS-VLA}
}
```

---

## Acknowledgements

This codebase builds upon the open-source [LeRobot](https://github.com/huggingface/lerobot), [SmolVLA](https://huggingface.co/lerobot/smolvla_base), [$\pi_{0.5}$ / PaliGemma](https://huggingface.co/lerobot/pi05_base), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) ecosystems.

## License

Released under the [MIT License](LICENSE).
