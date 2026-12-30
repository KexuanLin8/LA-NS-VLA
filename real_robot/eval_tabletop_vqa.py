"""Evaluate pretrained & SO-101 fine-tuned SmolVLA checkpoints on real tabletop VQA.

Grafts the 16 adapted text-decoder layers from each merged SmolVLA checkpoint into
SmolVLM2-500M-Video-Instruct (exact same grafting protocol as eval_vlm_graft.py) and
evaluates both 4-way MCQ accuracy/KL and open-ended answers on real SO-101 desk images.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import av
import torch
from PIL import Image
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.calibrate_smolvla import (
    POLICY_LAYER_PREFIX,
    add_model_arguments,
    find_decoder_layers,
    load_vlm,
)
from scripts.eval_vlm_graft import graft_decoder_weights, load_checkpoint, merge_candidate_adapters, select_decoder_state


# Each entry: (episode_idx, frame_frac, question, choices_4, correct_idx, tag)
# Choices are formatted A/B/C/D for exact 4-way MCQ log-prob & KL + open-ended greedy answer.
TABLETOP_QUESTIONS = [
    # Start-frame scene understanding (all 4 objects on desk, empty plate & empty box)
    (0, 0.0, "What yellow fruit is resting on the table?", ["Banana", "Apple", "Lemon", "Orange"], 0, "object_id"),
    (0, 0.0, "Which side of the image is the white round plate located on?", ["Right", "Left", "Top", "Bottom"], 0, "spatial"),
    (0, 0.0, "Which side of the image is the black-rimmed rectangular box located on?", ["Left", "Right", "Top", "Bottom"], 0, "spatial"),
    (0, 0.0, "How many small square blocks are visible on the table?", ["Three", "One", "Five", "Zero"], 0, "counting"),
    (0, 0.0, "Is there currently a banana inside the white plate?", ["No", "Yes", "Maybe", "Two"], 0, "state_start"),
    (10, 0.0, "What color is the rectangular open box on the left side of the table?", ["Black", "Red", "Yellow", "Green"], 0, "color"),
    (10, 0.0, "Which colors are the wooden and painted blocks on the table?", ["Red, blue, and brown", "Green, purple, and pink", "Only white", "Black and silver"], 0, "color"),
    (10, 0.0, "What device is positioned at the top center of the workspace?", ["Robotic arm", "Coffee mug", "Keyboard", "Laptop"], 0, "object_id"),
    (10, 0.0, "Is the red block currently inside the black box?", ["No", "Yes", "Under the plate", "Missing"], 0, "state_start"),
    # End-frame of Task A (yellow banana placed on the white plate)
    (0, 0.98, "What object is now resting on the white plate?", ["Yellow banana", "Red block", "Blue block", "Nothing"], 0, "state_end_A"),
    (8, 0.98, "Is the yellow banana placed on the white plate?", ["Yes", "No", "In the box", "On the floor"], 0, "state_end_A"),
    (26, 0.98, "Which container holds the yellow banana?", ["White plate", "Black box", "Blue bowl", "Paper cup"], 0, "state_end_A"),
    # End-frame of Task B (red block placed inside the black box)
    (10, 0.98, "What colored block is inside the black-rimmed box?", ["Red", "Yellow", "Green", "Purple"], 0, "state_end_B"),
    (18, 0.98, "Is there a red block inside the black box on the left?", ["Yes", "No", "On the plate", "Broken"], 0, "state_end_B"),
    (36, 0.98, "Which container holds the red block?", ["Black box", "White plate", "Glass jar", "Red tray"], 0, "state_end_B"),
    # General tabletop reasoning across diverse randomized layouts
    (44, 0.0, "What color is the tabletop surface?", ["White", "Blue", "Red", "Green"], 0, "color"),
    (44, 0.98, "How many bananas are on the white plate?", ["One", "Three", "Five", "Zero"], 0, "counting"),
    (54, 0.0, "What color is the block closest to the black box?", ["Blue", "Yellow", "Pink", "Purple"], 0, "spatial"),
    (54, 0.98, "Is the white plate empty?", ["Yes", "No", "Full of blocks", "Broken"], 0, "state_end_B"),
    (26, 0.0, "What shape is the white dish on the right side of the table?", ["Round", "Triangular", "Star", "Hexagonal"], 0, "shape"),
]


def extract_dataset_frame(dataset_root: Path, ep_idx: int, frac: float) -> Image.Image:
    """Extract frame at fraction `frac` of episode `ep_idx` from LeRobotDataset or raw_episodes."""
    raw_ep = dataset_root / f"ep_{ep_idx:04d}" / "desk.mp4"
    if raw_ep.is_file():
        with av.open(str(raw_ep)) as c:
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        idx = min(len(frames) - 1, max(0, int(round(frac * (len(frames) - 1)))))
        return Image.fromarray(frames[idx])

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/so101_dual_task", root=dataset_root, video_backend="pyav")
    ep_meta = ds.meta.episodes[ep_idx]
    start = int(ep_meta["dataset_from_index"])
    end = int(ep_meta["dataset_to_index"]) - 1
    g_idx = start + int(round(frac * (end - start)))
    item = ds[g_idx]
    img_t = item["observation.images.camera1"]  # (3, H, W) float [0, 1]
    arr = (img_t.permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(arr)


def graft_checkpoint_into_vlm(base_vlm, ckpt_path: Path, num_layers: int = 16):
    model = copy.deepcopy(base_vlm)
    standalone_prefix, decoder = find_decoder_layers(model, num_layers)
    raw_state, meta = load_checkpoint(str(ckpt_path), local_files_only=False, revision=None)
    selected = select_decoder_state(raw_state, standalone_prefix, POLICY_LAYER_PREFIX, num_layers)
    merged_state, _ = merge_candidate_adapters(decoder[:num_layers], selected, meta.get("lora_alpha"))
    graft_decoder_weights(decoder, merged_state, num_layers)
    return model


@torch.no_grad()
def evaluate_vlm_on_tabletop(model, processor, device, items, ref_probs=None):
    letters = ["A", "B", "C", "D"]
    letter_ids = [processor.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in letters]

    correct = 0
    kls = []
    probs_out = []
    records = []

    for idx, (img, q, choices, ans_idx, tag, ep_idx, frac) in enumerate(items):
        # 1) 4-way MCQ probability over A/B/C/D
        opts = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(4))
        mcq_prompt = (
            f"Answer the multiple-choice question about the image with a single letter (A, B, C, or D).\n"
            f"Question: {q}\n{opts}\nAnswer:"
        )
        msgs_mcq = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": mcq_prompt}]}]
        text_mcq = processor.apply_chat_template(msgs_mcq, add_generation_prompt=True)
        inputs_mcq = processor(text=[text_mcq], images=[[img]], return_tensors="pt").to(device)
        logits = model(**inputs_mcq).logits[0, -1, letter_ids].float()
        probs = F.softmax(logits, dim=-1).cpu()
        pred_idx = int(probs.argmax().item())
        is_ok = int(pred_idx == ans_idx)
        correct += is_ok
        probs_out.append(probs)

        kl_val = None
        if ref_probs is not None:
            p = ref_probs[idx].clamp_min(1e-8)
            q_p = probs.clamp_min(1e-8)
            kl_val = float((p * (p.log() - q_p.log())).sum().item())
            kls.append(kl_val)

        # 2) Open-ended generation (concise answer)
        open_prompt = f"{q} Answer concisely in a few words."
        msgs_open = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": open_prompt}]}]
        text_open = processor.apply_chat_template(msgs_open, add_generation_prompt=True)
        inputs_open = processor(text=[text_open], images=[[img]], return_tensors="pt").to(device)
        gen_ids = model.generate(**inputs_open, max_new_tokens=20, do_sample=False)
        gen_txt = processor.tokenizer.decode(
            gen_ids[0, inputs_open["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

        records.append({
            "ep_idx": ep_idx,
            "frac": frac,
            "tag": tag,
            "question": q,
            "choices": choices,
            "gt_letter": letters[ans_idx],
            "gt_answer": choices[ans_idx],
            "pred_letter": letters[pred_idx],
            "correct": bool(is_ok),
            "probs": [round(float(x), 4) for x in probs.tolist()],
            "kl_from_pristine": round(kl_val, 5) if kl_val is not None else 0.0,
            "open_ended_answer": gen_txt,
        })

    summary = {
        "num_questions": len(items),
        "mcq_accuracy": correct / max(1, len(items)),
        "mcq_correct": correct,
        "mean_mcq_kl": (sum(kls) / len(kls)) if kls else 0.0,
        "records": records,
    }
    return summary, probs_out


def main():
    p = argparse.ArgumentParser()
    add_model_arguments(p)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--checkpoint", action="append", default=[], help="name=path pairs")
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--save-frames-dir", type=Path, default=None)
    args = p.parse_args()

    print(f"Loading real SO-101 frames from {args.dataset_root}...", flush=True)
    frame_cache = {}
    items = []
    if args.save_frames_dir:
        args.save_frames_dir.mkdir(parents=True, exist_ok=True)
    for ep_idx, frac, q, choices, ans_idx, tag in TABLETOP_QUESTIONS:
        key = (ep_idx, frac)
        if key not in frame_cache:
            img = extract_dataset_frame(args.dataset_root, ep_idx, frac)
            frame_cache[key] = img
            if args.save_frames_dir:
                img.save(args.save_frames_dir / f"ep_{ep_idx:04d}_{int(frac*100):03d}.png")
        items.append((frame_cache[key], q, choices, ans_idx, tag, ep_idx, frac))

    base_vlm, processor, device, dtype = load_vlm(args)
    base_vlm.to(device).eval()

    results = {}
    print("Evaluating pristine SmolVLM2...", flush=True)
    pristine_res, ref_probs = evaluate_vlm_on_tabletop(base_vlm, processor, device, items, ref_probs=None)
    results["pristine"] = pristine_res
    print(f"  pristine: acc={pristine_res['mcq_accuracy']*100:.1f}% ({pristine_res['mcq_correct']}/{len(items)})", flush=True)

    for entry in args.checkpoint:
        name, path_str = entry.split("=", 1)
        ckpt_path = Path(path_str)
        print(f"Evaluating {name} ({ckpt_path})...", flush=True)
        model = graft_checkpoint_into_vlm(base_vlm, ckpt_path)
        model.to(device=device, dtype=dtype).eval()
        res, _ = evaluate_vlm_on_tabletop(model, processor, device, items, ref_probs=ref_probs)
        results[name] = res
        print(
            f"  {name}: acc={res['mcq_accuracy']*100:.1f}% ({res['mcq_correct']}/{len(items)}), "
            f"KL={res['mean_mcq_kl']:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved tabletop VQA results -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
