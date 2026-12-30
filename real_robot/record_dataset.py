"""Dual-task 30 FPS SO-101 data recorder with auto-HOME & automatic leader handoff.

State machine per episode:
  1. GOING_HOME  : Follower smoothly glides to saved HOME pose (min-jerk, safe speed).
  2. WAIT_RESET  : Follower holds steady at HOME (hands-free to arrange banana/blocks).
                   Press SPACE when tabletop is ready -> enters WAIT_LEADER.
  3. WAIT_LEADER : Follower still holds HOME. Move the leader arm close to HOME
                   (within tolerance for 0.4s) -> leader AUTOMATICALLY takes over
                   and RECORDING starts seamlessly with zero jump!
  4. RECORDING   : Live 30 Hz teleoperation & RAM-buffered recording (red border).
                   Press S (or SPACE) to SAVE, or D (or BACKSPACE) to DISCARD.
                   Follower immediately glides back to HOME for the next episode.

Other keys (in WAIT_RESET / WAIT_LEADER):
  A / B   - Manually switch task (default auto-alternates 10A -> 10B -> ...)
  ESC / Q - Safely stop & release torque (support follower arm!)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

from so101_common import (
    DEFAULT_FOLLOWER_PORT,
    DEFAULT_LEADER_PORT,
    JOINTS,
    REAL_ROBOT_DIR,
    TASKS,
    Settings,
    SmoothController,
    calibrated_limits,
    clamp,
    create_arms,
    load_home_pose,
    open_dual_cameras,
)

RAW_DIR = REAL_ROBOT_DIR / "raw_episodes"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--leader-port", default=DEFAULT_LEADER_PORT)
    p.add_argument("--follower-port", default=DEFAULT_FOLLOWER_PORT)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--target-per-task", type=int, default=30, help="Target episodes per task (default: 30)")
    p.add_argument("--block-size", type=int, default=10, help="Alternating block size (default: 10)")
    p.add_argument("--home-speed", type=float, default=45.0, help="Auto-return-to-HOME max speed deg/s")
    p.add_argument("--handoff-deg", type=float, default=12.0, help="Body joint tolerance (deg) for auto handoff")
    p.add_argument("--handoff-grip", type=float, default=20.0, help="Gripper tolerance (pts) for auto handoff")
    p.add_argument("--handoff-hold", type=float, default=0.4, help="Hold seconds within tolerance to start recording")
    p.add_argument("--out-dir", type=Path, default=RAW_DIR)
    return p.parse_args()


def min_jerk(tau: float) -> float:
    t = clamp(tau, 0.0, 1.0)
    return 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5


def interpolate_pose(start: dict[str, float], goal: dict[str, float], tau: float) -> dict[str, float]:
    s = min_jerk(tau)
    return {j: start[j] + (goal[j] - start[j]) * s for j in JOINTS}


def path_duration(start: dict[str, float], goal: dict[str, float], speed_deg_s: float) -> float:
    max_body = max(abs(goal[j] - start[j]) for j in JOINTS[:-1])
    max_grip = abs(goal["gripper"] - start["gripper"])
    return max(0.8, max_body / max(speed_deg_s, 10.0), max_grip / max(speed_deg_s * 1.8, 20.0))


def scan_existing(out_dir: Path) -> tuple[dict[str, int], int]:
    counts = {"A": 0, "B": 0}
    next_idx = 0
    if not out_dir.exists():
        return counts, next_idx
    for ep_dir in sorted(out_dir.glob("ep_*")):
        meta_path = ep_dir / "meta.json"
        if not meta_path.exists():
            continue
        try:
            idx = int(ep_dir.name.split("_")[1])
            next_idx = max(next_idx, idx + 1)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            tid = meta.get("task_id")
            if tid in counts:
                counts[tid] += 1
        except Exception:
            pass
    return counts, next_idx


def pick_next_task(counts: dict[str, int], target: int, block_size: int) -> str:
    if counts["A"] >= target and counts["B"] < target:
        return "B"
    if counts["B"] >= target and counts["A"] < target:
        return "A"
    block_a = counts["A"] // block_size
    block_b = counts["B"] // block_size
    if counts["A"] % block_size != 0:
        return "A"
    if counts["B"] % block_size != 0:
        return "B"
    return "A" if block_a <= block_b else "B"


def write_mp4_rgb(path: Path, frames_rgb: list[np.ndarray], fps: int) -> None:
    h, w = frames_rgb[0].shape[:2]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "ultrafast"}
        for img in frames_rgb:
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def save_episode_to_disk(
    out_dir: Path,
    ep_idx: int,
    task_id: str,
    fps: int,
    states: list[list[float]],
    actions: list[list[float]],
    timestamps: list[float],
    desk_frames: list[np.ndarray],
    wrist_frames: list[np.ndarray],
) -> Path:
    ep_dir = out_dir / f"ep_{ep_idx:04d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    t0 = timestamps[0]
    rel_t = np.asarray([t - t0 for t in timestamps], dtype=np.float64)
    np.savez_compressed(
        ep_dir / "data.npz",
        observation_state=np.asarray(states, dtype=np.float32),
        action=np.asarray(actions, dtype=np.float32),
        timestamp=rel_t,
    )
    write_mp4_rgb(ep_dir / "desk.mp4", desk_frames, fps=fps)
    write_mp4_rgb(ep_dir / "wrist.mp4", wrist_frames, fps=fps)
    meta = {
        "episode_index": ep_idx,
        "task_id": task_id,
        "task": TASKS[task_id],
        "fps": fps,
        "num_frames": len(states),
        "duration_s": float(rel_t[-1]) if len(rel_t) > 1 else 0.0,
        "joints": list(JOINTS),
        "use_degrees": True,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ep_dir


def render_hud(
    desk_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    state: str,
    task_id: str,
    counts: dict[str, int],
    target: int,
    rec_frames: int,
    rec_sec: float,
    body_err: float,
    grip_err: float,
    worst_joint: str,
    hold_frac: float,
    banner_msg: str,
    fps_meas: float,
) -> np.ndarray:
    desk_bgr = cv2.cvtColor(desk_rgb, cv2.COLOR_RGB2BGR)
    wrist_bgr = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)

    if state == "RECORDING":
        cv2.rectangle(desk_bgr, (2, 2), (desk_bgr.shape[1] - 3, desk_bgr.shape[0] - 3), (40, 40, 245), 6)
        cv2.rectangle(wrist_bgr, (2, 2), (wrist_bgr.shape[1] - 3, wrist_bgr.shape[0] - 3), (40, 40, 245), 6)
    elif state == "WAIT_LEADER":
        col = (60, 235, 130) if hold_frac > 0 else (70, 200, 255)
        cv2.rectangle(desk_bgr, (2, 2), (desk_bgr.shape[1] - 3, desk_bgr.shape[0] - 3), col, 4)

    canvas = np.hstack([desk_bgr, wrist_bgr])
    bar = np.zeros((118, canvas.shape[1], 3), dtype=np.uint8)
    bar[:] = (28, 20, 62) if state == "RECORDING" else (26, 28, 34)

    # Line 1: State & Key instruction
    if state == "GOING_HOME":
        s_txt = "RETURNING FOLLOWER TO HOME...  (Keep workspace clear)"
        s_col = (80, 210, 255)
    elif state == "WAIT_RESET":
        s_txt = "HOLDING AT HOME  |  Arrange objects, then press [SPACE] to arm leader handoff   [A/B]=Task  [Q]=Quit"
        s_col = (90, 235, 130)
    elif state == "WAIT_LEADER":
        if hold_frac > 0:
            s_txt = f"ALIGNED! HOLD STEADY -> AUTO-START ({int(hold_frac * 100)}%)   [ESC/BACKSPACE]=Cancel"
            s_col = (90, 245, 140)
        else:
            s_txt = (
                f"MOVE LEADER TO HOME -> err: {body_err:4.1f} deg ({worst_joint})  |  grip err: {grip_err:4.1f}   "
                f"[BACKSPACE]=Cancel"
            )
            s_col = (80, 215, 255)
    else:  # RECORDING
        s_txt = f"REC  {rec_sec:4.1f}s ({rec_frames}f)   |   Press [S] or [SPACE] to SAVE   |   Press [D] to DISCARD"
        s_col = (75, 95, 255)

    cv2.putText(bar, s_txt, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, s_col, 2, cv2.LINE_AA)

    # Line 2: Active Task
    task_col = (80, 235, 255) if task_id == "A" else (110, 125, 255)
    cv2.putText(
        bar,
        f"CURRENT TASK [{task_id}]: {TASKS[task_id]}",
        (16, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        task_col,
        2,
        cv2.LINE_AA,
    )

    # Line 3: Progress + Banner
    prog = (
        f"Progress:  Task A (Banana->Plate) {counts['A']}/{target}   |   "
        f"Task B (Red Block->Box) {counts['B']}/{target}   |   "
        f"Total {counts['A'] + counts['B']}/{target * 2}   |   {fps_meas:4.1f} Hz"
    )
    if banner_msg:
        prog = f"{prog}   ||   {banner_msg}"
    cv2.putText(bar, prog, (16, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (225, 225, 225), 1, cv2.LINE_AA)

    # Optional visual alignment bar during WAIT_LEADER
    if state == "WAIT_LEADER":
        bar_x, bar_y, bar_w, bar_h = 16, 104, canvas.shape[1] - 32, 8
        cv2.rectangle(bar, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (65, 68, 76), -1)
        closeness = clamp(1.0 - max(body_err / 60.0, grip_err / 80.0), 0.0, 1.0)
        fill_w = int(bar_w * (hold_frac if hold_frac > 0 else closeness))
        fill_col = (80, 240, 130) if hold_frac > 0 else (80, 200, 255)
        cv2.rectangle(bar, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_col, -1)

    return np.vstack([bar, canvas])


def main():
    args = parse_args()
    home_pose = load_home_pose()
    if home_pose is None:
        raise RuntimeError(
            "HOME pose not found (real_robot/home_pose.json). "
            "Run teleop_preview.py first and press H to save HOME."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    counts, next_ep_idx = scan_existing(args.out_dir)
    task_id = pick_next_task(counts, args.target_per_task, args.block_size)

    leader, follower = create_arms(args.leader_port, args.follower_port)
    limits = calibrated_limits(follower)
    # Clamp saved HOME inside calibrated limits
    home_pose = {j: clamp(float(home_pose[j]), *limits[j]) for j in JOINTS}

    settings = Settings(fps=float(args.fps), follow_speed=95.0, follow_gripper_speed=160.0)
    cams = open_dual_cameras(fps=args.fps)
    win_name = "LA-NS-VLA SO-101 Auto-HOME Recorder (30 FPS)"

    try:
        for role, cam in cams.items():
            cam.connect()
            print(f"[CAM] {role} connected", flush=True)

        print(f"[INFO] Loaded HOME: { {k: round(v, 1) for k, v in home_pose.items()} }", flush=True)
        print(f"[INFO] Existing episodes: A={counts['A']}, B={counts['B']}, next=ep_{next_ep_idx:04d}", flush=True)
        print("Support follower arm while connecting; keep workspace clear.", flush=True)

        leader.connect(calibrate=False)
        if not leader.is_calibrated:
            raise RuntimeError("Leader calibration mismatch.")
        follower.connect(calibrate=False)

        obs = follower.get_observation()
        observed = {j: obs[j + ".pos"] for j in JOINTS}
        now = time.perf_counter()

        # State machine initialization: start by smoothly gliding follower to HOME
        state = "GOING_HOME"
        move_start_pose = dict(observed)
        move_start_t = now
        move_dur = path_duration(move_start_pose, home_pose, args.home_speed)

        controller: SmoothController | None = None
        handoff_offset: dict[str, float] = {j: 0.0 for j in JOINTS}
        handoff_blend_t = 0.0
        handoff_blend_dur = 0.4
        close_since: float | None = None

        rec_start_t = 0.0
        buf_states: list[list[float]] = []
        buf_actions: list[list[float]] = []
        buf_times: list[float] = []
        buf_desk: list[np.ndarray] = []
        buf_wrist: list[np.ndarray] = []

        last_cmd_t = now
        fps_ema = float(args.fps)
        banner_msg = ""
        banner_until = 0.0

        print(f"[HOME] Smoothly moving follower to HOME ({move_dur:.1f}s)...", flush=True)
        time.sleep(1.0 / settings.fps)

        def start_going_home(cur_pose: dict[str, float], cur_t: float):
            nonlocal state, move_start_pose, move_start_t, move_dur, close_since, controller
            state = "GOING_HOME"
            move_start_pose = dict(cur_pose)
            move_start_t = cur_t
            move_dur = path_duration(move_start_pose, home_pose, args.home_speed)
            close_since = None
            controller = None

        while True:
            tick = time.perf_counter()
            obs = follower.get_observation()
            act = leader.get_action()
            observed = {j: obs[j + ".pos"] for j in JOINTS}
            leader_pose = {j: act[j + ".pos"] for j in JOINTS}

            now = time.perf_counter()
            dt = now - last_cmd_t
            last_cmd_t = now
            if dt > 0:
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            body_errs = {j: abs(leader_pose[j] - home_pose[j]) for j in JOINTS[:-1]}
            worst_joint = max(body_errs, key=body_errs.get)
            body_err = body_errs[worst_joint]
            grip_err = abs(leader_pose["gripper"] - home_pose["gripper"])
            hold_frac = 0.0

            # --- Control law by state ---
            if state == "GOING_HOME":
                tau = (now - move_start_t) / max(move_dur, 1e-3)
                cmd = interpolate_pose(move_start_pose, home_pose, tau)
                follower.send_action({j + ".pos": cmd[j] for j in JOINTS})
                if tau >= 1.0:
                    state = "WAIT_RESET"
                    print("[WAIT_RESET] Follower holding at HOME. Arrange objects, then press SPACE.", flush=True)

            elif state == "WAIT_RESET":
                cmd = dict(home_pose)
                follower.send_action({j + ".pos": cmd[j] for j in JOINTS})

            elif state == "WAIT_LEADER":
                cmd = dict(home_pose)
                follower.send_action({j + ".pos": cmd[j] for j in JOINTS})
                is_close = (body_err <= args.handoff_deg) and (grip_err <= args.handoff_grip)
                if is_close:
                    if close_since is None:
                        close_since = now
                    hold_frac = clamp((now - close_since) / max(args.handoff_hold, 0.05), 0.0, 1.0)
                    if (now - close_since) >= args.handoff_hold:
                        # Seamless handoff into RECORDING!
                        controller = SmoothController(observed, limits, settings, now)
                        # Already aligned within tolerance -> enter FOLLOW immediately with smooth offset blend
                        controller.follow_started = now - settings.ramp_seconds
                        handoff_offset = {
                            j: (home_pose[j] - leader_pose[j] if j != "gripper" else 0.0)
                            for j in JOINTS
                        }
                        handoff_blend_t = now
                        state = "RECORDING"
                        rec_start_t = now
                        buf_states.clear()
                        buf_actions.clear()
                        buf_times.clear()
                        buf_desk.clear()
                        buf_wrist.clear()
                        print(f"[REC AUTO-START] ep_{next_ep_idx:04d} | Task {task_id}: {TASKS[task_id]}", flush=True)
                else:
                    close_since = None

            elif state == "RECORDING":
                assert controller is not None
                # Blend out the tiny handoff residual smoothly over 0.4s so start has zero jerk
                alpha = 1.0 - clamp((now - handoff_blend_t) / handoff_blend_dur, 0.0, 1.0)
                desired = {j: leader_pose[j] + alpha * handoff_offset[j] for j in JOINTS}
                cmd = controller.step(observed, desired, now, dt)
                follower.send_action({j + ".pos": cmd[j] for j in JOINTS})

            # --- Read cameras & buffer if RECORDING ---
            desk_rgb = cams["desk"].async_read(timeout_ms=500)
            wrist_rgb = cams["wrist"].async_read(timeout_ms=500)

            if state == "RECORDING":
                buf_states.append([observed[j] for j in JOINTS])
                buf_actions.append([cmd[j] for j in JOINTS])
                buf_times.append(now)
                buf_desk.append(desk_rgb.copy())
                buf_wrist.append(wrist_rgb.copy())

            msg = banner_msg if now < banner_until else ""
            rec_sec = (now - rec_start_t) if state == "RECORDING" else 0.0
            hud = render_hud(
                desk_rgb,
                wrist_rgb,
                state,
                task_id,
                counts,
                args.target_per_task,
                len(buf_states),
                rec_sec,
                body_err,
                grip_err,
                worst_joint,
                hold_frac,
                msg,
                fps_ema,
            )
            cv2.imshow(win_name, hud)
            key = cv2.waitKey(1) & 0xFF

            # --- Key handling ---
            if state == "WAIT_RESET":
                if key in (ord(" "), 13):  # SPACE or ENTER
                    state = "WAIT_LEADER"
                    close_since = None
                    print("[WAIT_LEADER] Move leader arm to HOME to auto-start recording...", flush=True)
                elif key in (ord("a"), ord("A")):
                    task_id = "A"
                    banner_msg = "Switched to Task A"
                    banner_until = now + 2.0
                elif key in (ord("b"), ord("B")):
                    task_id = "B"
                    banner_msg = "Switched to Task B"
                    banner_until = now + 2.0
                elif key in (ord("q"), ord("Q"), 27):
                    print("\n[STOP] User exited cleanly.", flush=True)
                    break

            elif state == "WAIT_LEADER":
                if key in (8, 27):  # BACKSPACE or ESC cancels back to WAIT_RESET
                    state = "WAIT_RESET"
                    close_since = None
                    banner_msg = "Back to WAIT_RESET"
                    banner_until = now + 2.0
                elif key in (ord("a"), ord("A")):
                    task_id = "A"
                    banner_msg = "Switched to Task A"
                    banner_until = now + 2.0
                elif key in (ord("b"), ord("B")):
                    task_id = "B"
                    banner_msg = "Switched to Task B"
                    banner_until = now + 2.0
                elif key in (ord("q"), ord("Q")):
                    print("\n[STOP] User exited cleanly.", flush=True)
                    break

            elif state == "RECORDING":
                if key in (ord("s"), ord("S"), ord(" ")):
                    if len(buf_states) < args.fps:
                        banner_msg = "Too short (<1s), discarded!"
                        banner_until = now + 2.5
                        print("[DISCARD] Episode too short (<1s).", flush=True)
                    else:
                        t_save0 = time.perf_counter()
                        ep_dir = save_episode_to_disk(
                            args.out_dir,
                            next_ep_idx,
                            task_id,
                            args.fps,
                            buf_states,
                            buf_actions,
                            buf_times,
                            buf_desk,
                            buf_wrist,
                        )
                        save_dt = time.perf_counter() - t_save0
                        counts[task_id] += 1
                        print(
                            f"[SAVED] {ep_dir.name} | Task {task_id} | {len(buf_states)} frames "
                            f"({len(buf_states)/args.fps:.1f}s) in {save_dt:.2f}s | "
                            f"Totals: A={counts['A']}, B={counts['B']}",
                            flush=True,
                        )
                        banner_msg = f"SAVED {ep_dir.name} ({len(buf_states)}f) -> Returning HOME"
                        banner_until = time.perf_counter() + 3.0
                        next_ep_idx += 1
                        task_id = pick_next_task(counts, args.target_per_task, args.block_size)
                    buf_states.clear()
                    buf_actions.clear()
                    buf_times.clear()
                    buf_desk.clear()
                    buf_wrist.clear()
                    cur_obs = follower.get_observation()
                    start_going_home({j: cur_obs[j + ".pos"] for j in JOINTS}, time.perf_counter())
                    last_cmd_t = time.perf_counter()

                elif key in (ord("d"), ord("D"), 8):
                    print(f"[DISCARD] Cancelled ep_{next_ep_idx:04d} ({len(buf_states)} frames).", flush=True)
                    banner_msg = "DISCARDED -> Returning HOME"
                    banner_until = time.perf_counter() + 2.5
                    buf_states.clear()
                    buf_actions.clear()
                    buf_times.clear()
                    buf_desk.clear()
                    buf_wrist.clear()
                    cur_obs = follower.get_observation()
                    start_going_home({j: cur_obs[j + ".pos"] for j in JOINTS}, time.perf_counter())
                    last_cmd_t = time.perf_counter()

            else:  # GOING_HOME
                if key in (ord("q"), ord("Q"), 27):
                    print("\n[STOP] User exited during GOING_HOME.", flush=True)
                    break

            sleep_s = (1.0 / settings.fps) - (time.perf_counter() - tick)
            if sleep_s > 0:
                time.sleep(sleep_s)

    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C received; releasing follower torque.", flush=True)
    finally:
        cv2.destroyAllWindows()
        for role, cam in cams.items():
            try:
                cam.disconnect()
            except Exception:
                pass
        for dev, name in ((follower, "follower"), (leader, "leader")):
            if dev.bus.is_connected:
                try:
                    dev.disconnect()
                except Exception as exc:
                    print(f"[WARN] Cleanup failed for {name}: {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
