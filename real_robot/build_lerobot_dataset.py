"""Convert raw SO-101 episodes (real_robot/raw_episodes/) into a standard LeRobotDataset v3.

Feature names match lerobot/smolvla_base natively:
  - observation.state          : float32 (6,) in degrees/gripper-pts
  - action                     : float32 (6,) in degrees/gripper-pts
  - observation.images.camera1 : video (480, 640, 3) desk camera
  - observation.images.camera2 : video (480, 640, 3) wrist camera
  - task                       : language instruction string
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import av
import numpy as np
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REAL_ROBOT_DIR = Path(__file__).resolve().parent
RAW_DIR = REAL_ROBOT_DIR / "raw_episodes"
OUT_ROOT = REAL_ROBOT_DIR / "datasets" / "so101_dual_task"
REPO_ID = "local/so101_dual_task"
JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def decode_mp4_rgb(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def main() -> None:
    t0 = time.perf_counter()
    eps = sorted(RAW_DIR.glob("ep_*"))
    if not eps:
        raise RuntimeError(f"No episodes found in {RAW_DIR}")

    if OUT_ROOT.exists():
        print(f"Removing existing {OUT_ROOT}...")
        shutil.rmtree(OUT_ROOT)

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": JOINTS,
        },
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": JOINTS,
        },
        "observation.images.camera1": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.camera2": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
    }

    # Short GOP (g=15) makes random-access seeking fast during SmolVLA training while keeping MP4 compact!
    rgb_enc = RGBEncoderConfig(vcodec="h264", pix_fmt="yuv420p", g=15, crf=22)

    ds = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=30,
        features=features,
        root=OUT_ROOT,
        robot_type="so101_follower",
        use_videos=True,
        streaming_encoding=True,
        rgb_encoder=rgb_enc,
        encoder_threads=4,
    )

    total_frames = 0
    for i, ep_dir in enumerate(eps):
        meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
        data = np.load(ep_dir / "data.npz")
        states = data["observation_state"].astype(np.float32)
        actions = data["action"].astype(np.float32)
        desk_frames = decode_mp4_rgb(ep_dir / "desk.mp4")
        wrist_frames = decode_mp4_rgb(ep_dir / "wrist.mp4")

        n = len(states)
        assert n == len(actions) == len(desk_frames) == len(wrist_frames), (
            f"Frame mismatch in {ep_dir.name}: {n}, {len(desk_frames)}, {len(wrist_frames)}"
        )
        task_str = meta["task"]
        for t in range(n):
            ds.add_frame(
                {
                    "observation.state": states[t],
                    "action": actions[t],
                    "observation.images.camera1": desk_frames[t],
                    "observation.images.camera2": wrist_frames[t],
                    "task": task_str,
                }
            )
        ds.save_episode()
        total_frames += n
        if (i + 1) % 10 == 0 or (i + 1) == len(eps):
            print(
                f"[{i+1:02d}/{len(eps):02d}] saved {ep_dir.name} ({meta['task_id']}, {n}f) | "
                f"total={total_frames}f | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    ds.finalize()
    print(f"\nDataset finalized at {OUT_ROOT} in {time.perf_counter()-t0:.1f}s")

    # Quick read-back verification
    ds_check = LeRobotDataset(REPO_ID, root=OUT_ROOT)
    print(f"Verified read-back: num_episodes={ds_check.num_episodes}, num_frames={ds_check.num_frames}")
    s0 = ds_check[0]
    s_last = ds_check[len(ds_check) - 1]
    print("Sample 0 keys & shapes:", {k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in s0.items()})
    print("Sample last task:", s_last["task"])


if __name__ == "__main__":
    main()
