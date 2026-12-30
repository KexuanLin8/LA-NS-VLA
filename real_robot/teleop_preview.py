"""Safe smooth-start SO-101 teleoperation + live dual-camera preview.

Controls (click the preview window to focus):
  H     - Save current follower pose as HOME reference (real_robot/home_pose.json)
  Q/ESC - Safely stop and release follower torque
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from so101_common import (
    DEFAULT_FOLLOWER_PORT,
    DEFAULT_LEADER_PORT,
    JOINTS,
    Settings,
    SmoothController,
    calibrated_limits,
    create_arms,
    load_home_pose,
    open_dual_cameras,
    save_home_pose,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--leader-port", default=DEFAULT_LEADER_PORT)
    p.add_argument("--follower-port", default=DEFAULT_FOLLOWER_PORT)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-cameras", action="store_true", help="Run teleoperation without opening cameras")
    p.add_argument("--duration", type=float, default=0.0, help="Optional auto-stop seconds (0 = until Q/Ctrl+C)")
    return p.parse_args()


def render_preview(desk_rgb: np.ndarray, wrist_rgb: np.ndarray, controller: SmoothController, fps_meas: float, home_saved: bool):
    desk_bgr = cv2.cvtColor(desk_rgb, cv2.COLOR_RGB2BGR)
    wrist_bgr = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)
    canvas = np.hstack([desk_bgr, wrist_bgr])

    # Top HUD bar
    bar = np.zeros((58, canvas.shape[1], 3), dtype=np.uint8)
    bar[:] = (30, 32, 36)
    phase_color = (80, 210, 255) if controller.phase == "ALIGN" else (80, 235, 130)
    cv2.putText(
        bar,
        f"PHASE: {controller.phase}  |  Err: {controller.max_angle_error:4.1f} deg  |  Loop: {fps_meas:4.1f} Hz",
        (16, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        phase_color,
        2,
        cv2.LINE_AA,
    )
    home_str = "HOME saved" if home_saved else "HOME not set (press H)"
    cv2.putText(
        bar,
        f"[H] Save HOME ({home_str})    [Q / ESC] Safe Stop    Left: Desk (camera1)    Right: Wrist (camera2)",
        (16, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, canvas])


def main():
    args = parse_args()
    leader, follower = create_arms(args.leader_port, args.follower_port)
    limits = calibrated_limits(follower)
    settings = Settings(fps=float(args.fps))

    cams = {} if args.no_cameras else open_dual_cameras(fps=args.fps)
    win_name = "SO-101 Teleop & Dual Camera Preview"

    try:
        for role, cam in cams.items():
            cam.connect()
            print(f"[CAM] {role} connected", flush=True)

        print("Support follower arm while connecting; keep path clear.", flush=True)
        leader.connect(calibrate=False)
        if not leader.is_calibrated:
            raise RuntimeError("Leader calibration mismatch.")
        follower.connect(calibrate=False)

        obs = follower.get_observation()
        initial = {j: obs[j + ".pos"] for j in JOINTS}
        now = time.perf_counter()
        controller = SmoothController(initial, limits, settings, now)
        last_cmd_t = now
        start_t = now
        fps_ema = float(args.fps)
        home_saved = load_home_pose() is not None
        prev_phase = controller.phase

        print("[ALIGN] Hold leader steady while follower smoothly aligns...", flush=True)
        time.sleep(1.0 / settings.fps)

        while True:
            tick = time.perf_counter()
            obs = follower.get_observation()
            act = leader.get_action()
            observed = {j: obs[j + ".pos"] for j in JOINTS}
            desired = {j: act[j + ".pos"] for j in JOINTS}

            now = time.perf_counter()
            dt = now - last_cmd_t
            cmd = controller.step(observed, desired, now, dt)
            follower.send_action({j + ".pos": cmd[j] for j in JOINTS})
            last_cmd_t = now
            if dt > 0:
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            if controller.phase != prev_phase:
                print("[FOLLOW] Aligned! Smooth tracking active. Press H to save HOME, Q to quit.", flush=True)
                prev_phase = controller.phase

            if cams:
                desk_rgb = cams["desk"].async_read(timeout_ms=500)
                wrist_rgb = cams["wrist"].async_read(timeout_ms=500)
                frame = render_preview(desk_rgb, wrist_rgb, controller, fps_ema, home_saved)
                cv2.imshow(win_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("\n[STOP] User requested safe exit.", flush=True)
                    break
                if key in (ord("h"), ord("H")):
                    save_home_pose(observed)
                    home_saved = True
                    print(f"[HOME] Saved HOME pose: { {k: round(v, 1) for k, v in observed.items()} }", flush=True)

            if args.duration > 0 and (now - start_t) >= args.duration:
                print(f"\n[STOP] Reached test duration ({args.duration:.1f}s).", flush=True)
                break

            sleep_s = (1.0 / settings.fps) - (time.perf_counter() - tick)
            if sleep_s > 0:
                time.sleep(sleep_s)

    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C received; releasing follower torque.", flush=True)
    finally:
        if cams:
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
