"""Read-only hardware verification for SO-101 arms + dual cameras.

Never enables torque, never writes registers, never moves any motor.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import serial.tools.list_ports as list_ports

OUT_DIR = Path(__file__).resolve().parent / "hardware_check"
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def probe_com_ports() -> None:
    print("=== 1. Serial / COM Ports ===")
    ports = list(list_ports.comports())
    if not ports:
        print("  [NONE] No COM ports detected by Windows.")
        return

    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    motors = {
        name: Motor(idx, "sts3215", MotorNormMode.RANGE_M100_100)
        for idx, name in enumerate(JOINTS, 1)
    }

    for p in ports:
        print(f"  Port {p.device}: {p.description} | HWID={p.hwid}")
        bus = FeetechMotorsBus(port=p.device, motors=motors)
        try:
            bus.connect(handshake=False)
            pos = bus.sync_read("Present_Position", normalize=False, num_retry=1)
            volts = {}
            for name in JOINTS:
                try:
                    volts[name] = bus.read("Present_Voltage", name, normalize=False, num_retry=0) / 10.0
                except Exception:
                    volts[name] = -1.0
            v_str = ", ".join(f"{v:.1f}V" for v in volts.values())
            p_str = ", ".join(f"{k[:4]}={v}" for k, v in pos.items())
            print(f"    -> SO-101 BUS OK! Pos: [{p_str}]")
            print(f"    -> Voltages: [{v_str}]")
        except Exception as exc:
            print(f"    -> Not an active SO-101 bus (or unpowered): {exc}")
        finally:
            try:
                bus.disconnect(disable_torque=False)
            except Exception:
                pass


def probe_cameras() -> None:
    print("\n=== 2. Cameras (Windows PnP + OpenCV DSHOW) ===")
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-PnpDevice -PresentOnly | Where-Object { $_.Class -in @('Camera','Image') } | Select-Object Status, FriendlyName, InstanceId | Format-Table -AutoSize",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout.strip():
        print(res.stdout.strip())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        # Warm up a few frames and measure real FPS
        ok = False
        frame = None
        for _ in range(5):
            ok, frame = cap.read()
        t0 = time.perf_counter()
        n_ok = 0
        for _ in range(20):
            r, f = cap.read()
            if r and f is not None:
                n_ok += 1
                frame = f
        elapsed = time.perf_counter() - t0
        cap.release()

        if frame is not None and n_ok > 0:
            h, w = frame.shape[:2]
            fps = n_ok / max(elapsed, 1e-6)
            save_path = OUT_DIR / f"cam_{idx}.jpg"
            cv2.imwrite(str(save_path), frame)
            print(f"  OpenCV DSHOW idx={idx}: {w}x{h} @ {fps:.1f} FPS -> saved {save_path}")
        else:
            print(f"  OpenCV DSHOW idx={idx}: opened but failed to read frames.")


if __name__ == "__main__":
    probe_com_ports()
    probe_cameras()
