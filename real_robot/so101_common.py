"""Shared SO-101 hardware, safety controller, and DirectShow camera utilities.

Uses the proven smooth-start controller (rate + tracking-error + calibrated-range bounds)
and binds desk/wrist cameras by DirectShow device name so USB re-plugging never swaps them.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import av
import av.logging
from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.motors.feetech import OperatingMode
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

REAL_ROBOT_DIR = Path(__file__).resolve().parent
CALIBRATION_DIR = REAL_ROBOT_DIR / "calibration"
HOME_POSE_PATH = REAL_ROBOT_DIR / "home_pose.json"

DEFAULT_LEADER_PORT = "COM3"
DEFAULT_FOLLOWER_PORT = "COM4"

DESK_CAM_NAME = "C20-C28B-1.0"
WRIST_CAM_NAME = "Integrated Camera"

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

TASKS: Dict[str, str] = {
    "A": "Pick up the yellow banana and place it on the plate.",
    "B": "Pick up the red block and place it into the box.",
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class Settings:
    fps: float = 30.0
    startup_speed: float = 15.0
    follow_speed: float = 95.0
    startup_gripper_speed: float = 25.0
    follow_gripper_speed: float = 160.0
    startup_lead: float = 10.0
    follow_lead: float = 35.0
    startup_gripper_lead: float = 15.0
    follow_gripper_lead: float = 40.0
    angle_tolerance: float = 3.5
    gripper_tolerance: float = 6.0
    settle_seconds: float = 0.5
    ramp_seconds: float = 1.0
    startup_timeout: float = 60.0
    max_gap: float = 0.35


class SmoothController:
    """Rate-limited, tracking-bounded controller with measured-pose ALIGN -> FOLLOW handoff."""

    def __init__(self, initial: dict[str, float], limits: dict[str, tuple[float, float]], settings: Settings, now: float):
        self.settings = settings
        self.limits = limits
        self.validate(initial)
        self.command = dict(initial)
        self.started = now
        self.close_since: float | None = None
        self.follow_started: float | None = None
        self.max_angle_error = 0.0
        self.gripper_error = 0.0
        self.limited: list[str] = []

    @staticmethod
    def validate(pose: dict[str, float]) -> None:
        if set(pose) != set(JOINTS) or not all(math.isfinite(pose[name]) for name in JOINTS):
            raise ValueError("Expected six finite SO-101 joint positions.")

    @property
    def phase(self) -> str:
        return "ALIGN" if self.follow_started is None else "FOLLOW"

    def step(self, observed: dict[str, float], desired: dict[str, float], now: float, dt: float) -> dict[str, float]:
        self.validate(observed)
        self.validate(desired)
        s = self.settings
        if not math.isfinite(dt) or dt < 0:
            raise RuntimeError(f"Invalid control interval {dt!r}; stopping.")
        if dt > s.max_gap:
            # Clamp rare OS scheduling jitter during video preview instead of hard-crashing,
            # while still keeping per-step displacement strictly bounded.
            dt = s.max_gap
        if dt == 0:
            return dict(self.command)

        target = {name: clamp(desired[name], *self.limits[name]) for name in JOINTS}
        self.limited = [name for name in JOINTS if target[name] != desired[name]]
        self.max_angle_error = max(abs(target[name] - observed[name]) for name in JOINTS[:-1])
        self.gripper_error = abs(target["gripper"] - observed["gripper"])

        if self.follow_started is None:
            close = self.max_angle_error <= s.angle_tolerance and self.gripper_error <= s.gripper_tolerance
            self.close_since = (now if self.close_since is None else self.close_since) if close else None
            if self.close_since is not None and now - self.close_since >= s.settle_seconds:
                self.follow_started = now
            elif now - self.started >= s.startup_timeout:
                raise RuntimeError("Alignment timed out. Check pose, obstructions and calibration.")

        mix = 0.0 if self.follow_started is None else clamp((now - self.follow_started) / s.ramp_seconds, 0.0, 1.0)
        next_command: dict[str, float] = {}
        for name in JOINTS:
            is_grip = name == "gripper"
            slow = s.startup_gripper_speed if is_grip else s.startup_speed
            fast = s.follow_gripper_speed if is_grip else s.follow_speed
            lead_slow = s.startup_gripper_lead if is_grip else s.startup_lead
            lead_fast = s.follow_gripper_lead if is_grip else s.follow_lead
            distance = (slow + (fast - slow) * mix) * dt
            lead = lead_slow + (lead_fast - lead_slow) * mix
            low = max(self.command[name] - distance, observed[name] - lead, self.limits[name][0])
            high = min(self.command[name] + distance, observed[name] + lead, self.limits[name][1])
            if low > high:
                # Re-anchor to measured pose within calibrated limits safely.
                next_command[name] = clamp(observed[name], *self.limits[name])
            else:
                next_command[name] = clamp(target[name], low, high)
        self.command = next_command
        return dict(next_command)


def configure_at_current_pose(robot: SO101Follower) -> None:
    """Configure follower with torque off; verify hold targets before enabling torque."""
    bus = robot.bus
    if not robot.calibration or not robot.is_calibrated:
        raise RuntimeError("Follower calibration missing or inconsistent with servo EEPROM.")
    bus.disable_torque()
    bus.configure_motors()
    for name in bus.motors:
        bus.write("Operating_Mode", name, OperatingMode.POSITION.value)
        bus.write("P_Coefficient", name, robot.config.position_p_coefficient)
        bus.write("I_Coefficient", name, robot.config.position_i_coefficient)
        bus.write("D_Coefficient", name, robot.config.position_d_coefficient)
        if name == "gripper":
            bus.write("Max_Torque_Limit", name, 500)
            bus.write("Protection_Current", name, 250)
            bus.write("Overload_Torque", name, 25)
    current = bus.sync_read("Present_Position", normalize=False, num_retry=2)
    for name in bus.motors:
        bus.write("Goal_Position", name, current[name], normalize=False)
        if bus.read("Goal_Position", name, normalize=False) != current[name]:
            raise RuntimeError(f"{name}: initial hold target could not be verified.")
    bus.enable_torque()


class SafeSO101Follower(SO101Follower):
    def configure(self) -> None:
        configure_at_current_pose(self)


def calibrated_limits(robot: SO101Follower) -> dict[str, tuple[float, float]]:
    limits: dict[str, tuple[float, float]] = {}
    for name in JOINTS:
        c = robot.calibration[name]
        if c.range_min >= c.range_max:
            raise ValueError(f"Invalid calibration range for {name}")
        if name == "gripper":
            limits[name] = (0.0, 100.0)
        else:
            half_span = (c.range_max - c.range_min) * 180.0 / 4095.0
            limits[name] = (-half_span, half_span)
    return limits


def create_arms(leader_port: str = DEFAULT_LEADER_PORT, follower_port: str = DEFAULT_FOLLOWER_PORT):
    leader = SO101Leader(
        SO101LeaderConfig(
            port=leader_port,
            id="my_leader",
            calibration_dir=CALIBRATION_DIR / "leader",
            use_degrees=True,
        )
    )
    follower = SafeSO101Follower(
        SO101FollowerConfig(
            port=follower_port,
            id="my_follower",
            calibration_dir=CALIBRATION_DIR / "follower",
            use_degrees=True,
            max_relative_target=None,
        )
    )
    if not leader.calibration or not follower.calibration:
        raise RuntimeError(f"Expected calibration files under {CALIBRATION_DIR}")
    return leader, follower


def video_devices() -> list[str]:
    """List DirectShow video device names in exact OpenCV CAP_DSHOW index order."""
    av.logging.set_level(av.logging.INFO)
    with av.logging.Capture(True) as logs:
        try:
            av.open("video=dummy", format="dshow", options={"list_devices": "true"})
        except av.error.FFmpegError:
            pass
    av.logging.set_level(None)
    messages = [m.strip() for _, _, m in logs]
    return [
        m.strip('"')
        for m, kind in zip(messages, messages[1:])
        if m.startswith('"') and kind == "(video"
    ]


def open_dual_cameras(fps: int = 30, width: int = 640, height: int = 480) -> dict[str, OpenCVCamera]:
    devices = video_devices()
    cams: dict[str, OpenCVCamera] = {}
    for role, dev_name in (("desk", DESK_CAM_NAME), ("wrist", WRIST_CAM_NAME)):
        if devices.count(dev_name) != 1:
            raise RuntimeError(
                f"Expected camera '{dev_name}' ({role}) once, found DirectShow devices: {devices}"
            )
        idx = devices.index(dev_name)
        cams[role] = OpenCVCamera(
            OpenCVCameraConfig(
                index_or_path=idx,
                fps=fps,
                width=width,
                height=height,
                fourcc="MJPG",
                backend=Cv2Backends.DSHOW,
            )
        )
    return cams


def save_home_pose(pose: dict[str, float]) -> None:
    HOME_POSE_PATH.write_text(json.dumps(pose, indent=2), encoding="utf-8")


def load_home_pose() -> dict[str, float] | None:
    if not HOME_POSE_PATH.exists():
        return None
    return json.loads(HOME_POSE_PATH.read_text(encoding="utf-8"))
