from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping

from config import SERVO_CALIBRATION
from src.animatronics.servo_interface import EYE_H, LID_L, LID_R, ServoController, ServoName


@dataclass(frozen=True)
class AnimationFrame:
    duration_seconds: float
    targets: Mapping[ServoName, int]
    interpolate: bool = True


@dataclass(frozen=True)
class EyeAnimation:
    name: str
    frames: List[AnimationFrame]
    style_tags: tuple[str, ...] = field(default_factory=tuple)


def _raw_calibration_value(servo_name: ServoName, key: str) -> int:
    return int(SERVO_CALIBRATION[servo_name][key])


def _clamp_to_raw_servo_limits(servo_name: ServoName, angle: float) -> int:
    minimum = _raw_calibration_value(servo_name, "min")
    maximum = _raw_calibration_value(servo_name, "max")
    return max(minimum, min(maximum, int(round(angle))))


def _eye_pose(direction: str, travel_fraction: float) -> int:
    """Build eye targets from configured limits instead of fixed servo angles."""
    minimum = _raw_calibration_value(EYE_H, "min")
    maximum = _raw_calibration_value(EYE_H, "max")
    neutral = _raw_calibration_value(EYE_H, "neutral")
    fraction = max(0.0, min(1.0, travel_fraction))

    if direction == "left":
        target = neutral - (neutral - minimum) * fraction
    elif direction == "right":
        target = neutral + (maximum - neutral) * fraction
    elif direction == "center":
        target = neutral
    else:
        raise ValueError(f"Unknown eye pose direction: {direction}")

    return _clamp_to_raw_servo_limits(EYE_H, target)


# Eye pose constants are derived from config calibration. The fractions preserve
# the intended expressive size of each glance while letting servo limits change.
CENTER = _eye_pose("center", 0.0)
LEFT_TINY = _eye_pose("left", 0.14)
LEFT_SMALL = _eye_pose("left", 0.24)
LEFT_MEDIUM = _eye_pose("left", 0.43)
LEFT_LARGE = _eye_pose("left", 0.62)
RIGHT_TINY = _eye_pose("right", 0.14)
RIGHT_SMALL = _eye_pose("right", 0.24)
RIGHT_MEDIUM = _eye_pose("right", 0.43)
RIGHT_LARGE = _eye_pose("right", 0.62)


def _lid_pose_for_servo(servo_name: ServoName, openness_name: str) -> int:
    calibration = SERVO_CALIBRATION[servo_name]
    minimum = int(calibration["min"])
    maximum = int(calibration["max"])
    neutral = int(calibration["neutral"])
    open_angle = int(calibration["open"])
    closed_angle = int(calibration["closed"])

    # Interpolate between the measured hardware landmarks. This avoids assuming
    # both eyelids close in the same raw servo direction.
    pose_mix = {
        "wide": ("open", 1.0),
        "alert": ("open", 0.55),
        "open": ("neutral", 0.0),
        "relaxed": ("closed", 0.20),
        "mild_squint": ("closed", 0.45),
        "squint": ("closed", 0.70),
        "closed": ("closed", 1.0),
    }
    endpoint_name, amount = pose_mix[openness_name]

    if endpoint_name == "neutral":
        target = neutral
    elif endpoint_name == "open":
        target = neutral + (open_angle - neutral) * amount
    else:
        target = neutral + (closed_angle - neutral) * amount

    return _clamp_to_raw_servo_limits(servo_name, target)


LID_POSES = {
    pose_name: {
        LID_L: _lid_pose_for_servo(LID_L, pose_name),
        LID_R: _lid_pose_for_servo(LID_R, pose_name),
    }
    for pose_name in (
        "wide",
        "alert",
        "open",
        "relaxed",
        "mild_squint",
        "squint",
        "closed",
    )
}

NEUTRAL_FACE = {
    EYE_H: CENTER,
    **LID_POSES["open"],
}


def move(duration_seconds: float, **targets: int) -> AnimationFrame:
    return AnimationFrame(duration_seconds=duration_seconds, targets=targets, interpolate=True)


def hold(duration_seconds: float, **targets: int) -> AnimationFrame:
    return AnimationFrame(duration_seconds=duration_seconds, targets=targets, interpolate=False)


def both_lids(pose_name: str) -> Dict[ServoName, int]:
    """Return a paired eyelid pose in one frame so timing is synchronized."""
    return dict(LID_POSES[pose_name])


def left_lid(pose_name: str) -> Dict[ServoName, int]:
    return {LID_L: LID_POSES[pose_name][LID_L]}


def right_lid(pose_name: str) -> Dict[ServoName, int]:
    return {LID_R: LID_POSES[pose_name][LID_R]}


def blink(close_seconds: float = 0.08, open_seconds: float = 0.12, reopen_pose: str = "open") -> List[AnimationFrame]:
    closed_hold_seconds = max(0.04, close_seconds * 0.55)
    return [
        move(close_seconds, **both_lids("closed")),
        hold(closed_hold_seconds, **both_lids("closed")),
        move(open_seconds, **both_lids(reopen_pose)),
    ]


def neutral(duration_seconds: float = 0.18) -> AnimationFrame:
    return move(duration_seconds, **NEUTRAL_FACE)


def open_tail(primary_pose: str = "open", secondary_pose: str = "alert") -> List[AnimationFrame]:
    """A quiet natural ending phase, not a loop."""
    return [
        hold(0.42, **{EYE_H: CENTER, **both_lids(primary_pose)}),
        move(0.30, **{EYE_H: CENTER, **both_lids(secondary_pose)}),
        hold(0.36, **{EYE_H: CENTER, **both_lids(secondary_pose)}),
        move(0.30, **{EYE_H: CENTER, **both_lids(primary_pose)}),
        hold(0.36, **{EYE_H: CENTER, **both_lids(primary_pose)}),
        neutral(0.18),
    ]


def soft_tail() -> List[AnimationFrame]:
    return open_tail("relaxed", "open")


def alert_tail() -> List[AnimationFrame]:
    return open_tail("open", "alert")


def bright_tail() -> List[AnimationFrame]:
    return open_tail("alert", "wide")


ANIMATIONS_BY_CATEGORY: Dict[str, List[EyeAnimation]] = {
    "affection": [
        EyeAnimation(
            "soft_loving_look",
            [
                hold(0.10, **{EYE_H: CENTER, **both_lids("relaxed")}),
                move(0.30, **{EYE_H: RIGHT_TINY, **both_lids("relaxed")}),
                hold(0.14, **{EYE_H: RIGHT_TINY, **both_lids("relaxed")}),
                move(0.32, **{EYE_H: CENTER, **both_lids("relaxed")}),
                move(0.26, **{EYE_H: LEFT_TINY, **both_lids("relaxed")}),
                move(0.28, **{EYE_H: CENTER, **both_lids("relaxed")}),
                *blink(0.13, 0.18, "relaxed"),
                *soft_tail(),
            ],
            style_tags=("no_squint",),
        ),
        EyeAnimation(
            "playful_affection_wink",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.22, **{EYE_H: LEFT_TINY, **both_lids("open")}),
                hold(0.10, **{EYE_H: LEFT_TINY, **both_lids("open")}),
                move(0.09, **left_lid("closed")),
                hold(0.09, **left_lid("closed")),
                move(0.13, **left_lid("open")),
                move(0.24, **{EYE_H: CENTER, **both_lids("open")}),
                *blink(0.09, 0.13, "open"),
                *open_tail("open", "relaxed"),
            ],
            style_tags=("no_squint", "wink"),
        ),
    ],
    "confusion": [
        EyeAnimation(
            "uneven_confused_look",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.26, **{EYE_H: RIGHT_SMALL, **left_lid("squint"), **right_lid("open")}),
                hold(0.28, **{EYE_H: RIGHT_SMALL, **left_lid("squint"), **right_lid("open")}),
                *blink(0.09, 0.13, "open"),
                move(0.24, **{EYE_H: CENTER, **both_lids("open")}),
                *open_tail("open", "relaxed"),
            ],
            style_tags=("one_eye_squint",),
        ),
        EyeAnimation(
            "double_check_look",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.24, **{EYE_H: LEFT_SMALL, **both_lids("open")}),
                hold(0.12, **{EYE_H: LEFT_SMALL, **both_lids("open")}),
                move(0.26, **{EYE_H: RIGHT_SMALL, **both_lids("open")}),
                move(0.18, **{EYE_H: CENTER, **both_lids("mild_squint")}),
                hold(0.16, **{EYE_H: CENTER, **both_lids("mild_squint")}),
                move(0.18, **both_lids("open")),
                *blink(0.08, 0.12, "open"),
                *open_tail("open", "relaxed"),
            ],
            style_tags=("both_eye_squint",),
        ),
    ],
    "demo": [
        EyeAnimation(
            "presenter_sweep",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.32, **{EYE_H: LEFT_LARGE, **both_lids("alert")}),
                move(0.28, **{EYE_H: CENTER, **both_lids("alert")}),
                *blink(0.07, 0.10, "alert"),
                move(0.32, **{EYE_H: RIGHT_LARGE, **both_lids("alert")}),
                move(0.28, **{EYE_H: CENTER, **both_lids("open")}),
                *alert_tail(),
            ],
            style_tags=("no_squint",),
        ),
        EyeAnimation(
            "focused_demonstration",
            [
                hold(0.14, **NEUTRAL_FACE),
                move(0.22, **{EYE_H: RIGHT_TINY, **both_lids("open")}),
                move(0.24, **{EYE_H: CENTER, **both_lids("open")}),
                move(0.22, **both_lids("mild_squint")),
                hold(0.22, **both_lids("mild_squint")),
                move(0.22, **both_lids("open")),
                *blink(0.07, 0.11, "open"),
                *open_tail("open", "alert"),
            ],
            style_tags=("both_eye_squint",),
        ),
    ],
    "excitement": [
        EyeAnimation(
            "big_bright_sweep",
            [
                move(0.14, **{EYE_H: CENTER, **both_lids("wide")}),
                move(0.24, **{EYE_H: LEFT_LARGE, **both_lids("wide")}),
                move(0.28, **{EYE_H: RIGHT_LARGE, **both_lids("wide")}),
                move(0.22, **{EYE_H: CENTER, **both_lids("wide")}),
                *blink(0.05, 0.08, "wide"),
                hold(0.18, **{EYE_H: CENTER, **both_lids("wide")}),
                move(0.22, **both_lids("alert")),
                *bright_tail(),
            ],
            style_tags=("no_squint",),
        ),
        EyeAnimation(
            "excited_quick_glances",
            [
                hold(0.08, **NEUTRAL_FACE),
                move(0.14, **{EYE_H: RIGHT_MEDIUM, **both_lids("open")}),
                move(0.14, **{EYE_H: CENTER, **both_lids("open")}),
                move(0.14, **{EYE_H: LEFT_MEDIUM, **both_lids("open")}),
                move(0.14, **{EYE_H: CENTER, **both_lids("wide")}),
                *blink(0.05, 0.08, "alert"),
                hold(0.18, **{EYE_H: CENTER, **both_lids("alert")}),
                *bright_tail(),
            ],
            style_tags=("no_squint",),
        ),
    ],
    "farewell": [
        EyeAnimation(
            "gentle_goodbye_blink",
            [
                hold(0.16, **{EYE_H: CENTER, **both_lids("relaxed")}),
                move(0.42, **{EYE_H: RIGHT_TINY, **both_lids("relaxed")}),
                move(0.42, **{EYE_H: CENTER, **both_lids("relaxed")}),
                *blink(0.22, 0.28, "relaxed"),
                *soft_tail(),
            ],
            style_tags=("no_squint",),
        ),
        EyeAnimation(
            "small_parting_glance",
            [
                hold(0.12, **NEUTRAL_FACE),
                move(0.30, **{EYE_H: LEFT_SMALL, **both_lids("open")}),
                hold(0.20, **{EYE_H: LEFT_SMALL, **both_lids("open")}),
                move(0.30, **{EYE_H: CENTER, **both_lids("open")}),
                *blink(0.12, 0.18, "open"),
                *open_tail("open", "relaxed"),
            ],
            style_tags=("no_squint",),
        ),
    ],
    "greeting": [
        EyeAnimation(
            "friendly_hello",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.18, **both_lids("alert")),
                move(0.26, **{EYE_H: RIGHT_SMALL, **both_lids("alert")}),
                move(0.26, **{EYE_H: CENTER, **both_lids("alert")}),
                *blink(0.08, 0.12, "open"),
                *alert_tail(),
            ],
            style_tags=("no_squint",),
        ),
        EyeAnimation(
            "playful_greeting_wink",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.20, **{EYE_H: LEFT_TINY, **both_lids("open")}),
                move(0.10, **{**left_lid("closed"), **right_lid("alert")}),
                hold(0.08, **{**left_lid("closed"), **right_lid("alert")}),
                move(0.14, **{**left_lid("open"), **right_lid("open")}),
                move(0.24, **{EYE_H: CENTER, **both_lids("open")}),
                *blink(0.07, 0.12, "open"),
                *alert_tail(),
            ],
            style_tags=("no_squint", "wink"),
        ),
    ],
    "other": [
        EyeAnimation(
            "neutral_idle_blink",
            [
                hold(0.16, **NEUTRAL_FACE),
                move(0.32, **{EYE_H: RIGHT_TINY, **both_lids("open")}),
                move(0.32, **{EYE_H: CENTER, **both_lids("open")}),
                *blink(0.08, 0.12, "open"),
                *open_tail("open", "relaxed"),
            ],
            style_tags=("no_squint",),
        ),
        EyeAnimation(
            "mild_attention_shift",
            [
                hold(0.16, **NEUTRAL_FACE),
                move(0.32, **{EYE_H: LEFT_SMALL, **both_lids("open")}),
                hold(0.16, **{EYE_H: LEFT_SMALL, **both_lids("open")}),
                move(0.32, **{EYE_H: CENTER, **both_lids("alert")}),
                *blink(0.07, 0.11, "open"),
                *open_tail("open", "alert"),
            ],
            style_tags=("no_squint",),
        ),
    ],
    "question": [
        EyeAnimation(
            "curious_side_look",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.26, **{EYE_H: RIGHT_SMALL, **left_lid("mild_squint"), **right_lid("alert")}),
                hold(0.22, **{EYE_H: RIGHT_SMALL, **left_lid("mild_squint"), **right_lid("alert")}),
                move(0.28, **{EYE_H: CENTER, **both_lids("open")}),
                *blink(0.08, 0.12, "open"),
                *open_tail("open", "alert"),
            ],
            style_tags=("one_eye_squint",),
        ),
        EyeAnimation(
            "ask_and_wait",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.24, **{EYE_H: LEFT_SMALL, **both_lids("open")}),
                move(0.24, **{EYE_H: CENTER, **both_lids("open")}),
                *blink(0.08, 0.12, "alert"),
                hold(0.22, **{EYE_H: CENTER, **both_lids("alert")}),
                *open_tail("alert", "open"),
            ],
            style_tags=("no_squint",),
        ),
    ],
    "reactions": [
        EyeAnimation(
            "quick_reactive_widen",
            [
                hold(0.08, **NEUTRAL_FACE),
                move(0.12, **both_lids("wide")),
                move(0.18, **{EYE_H: RIGHT_MEDIUM, **both_lids("wide")}),
                move(0.18, **{EYE_H: CENTER, **both_lids("wide")}),
                *blink(0.05, 0.09, "open"),
                *open_tail("open", "wide"),
            ],
            style_tags=("no_squint",),
        ),
        EyeAnimation(
            "skeptical_side_eye",
            [
                hold(0.10, **NEUTRAL_FACE),
                move(0.28, **{EYE_H: LEFT_SMALL, **left_lid("squint"), **right_lid("open")}),
                hold(0.30, **{EYE_H: LEFT_SMALL, **left_lid("squint"), **right_lid("open")}),
                move(0.28, **{EYE_H: CENTER, **both_lids("open")}),
                *blink(0.08, 0.12, "open"),
                *open_tail("open", "alert"),
            ],
            style_tags=("one_eye_squint",),
        ),
    ],
    "sharing": [
        EyeAnimation(
            "calm_storytelling_look",
            [
                hold(0.16, **{EYE_H: CENTER, **both_lids("relaxed")}),
                move(0.50, **{EYE_H: RIGHT_SMALL, **both_lids("relaxed")}),
                hold(0.18, **{EYE_H: RIGHT_SMALL, **both_lids("relaxed")}),
                move(0.50, **{EYE_H: CENTER, **both_lids("relaxed")}),
                *blink(0.12, 0.18, "relaxed"),
                *soft_tail(),
            ],
            style_tags=("no_squint",),
        ),
        EyeAnimation(
            "reflective_sharing_glance",
            [
                hold(0.14, **NEUTRAL_FACE),
                move(0.34, **{EYE_H: LEFT_SMALL, **both_lids("relaxed")}),
                hold(0.22, **{EYE_H: LEFT_SMALL, **both_lids("relaxed")}),
                move(0.52, **{EYE_H: CENTER, **both_lids("open")}),
                *blink(0.10, 0.15, "open"),
                *open_tail("open", "relaxed"),
            ],
            style_tags=("no_squint",),
        ),
    ],
}


def summarize_animation_styles() -> Dict[str, List[str]]:
    summary: Dict[str, List[str]] = {
        "no_squint": [],
        "both_eye_squint": [],
        "one_eye_squint": [],
        "wink": [],
    }
    for category, animations in ANIMATIONS_BY_CATEGORY.items():
        for animation in animations:
            label = f"{category}.{animation.name}"
            for style_tag in animation.style_tags:
                summary.setdefault(style_tag, []).append(label)
    return summary


class EyeAnimationLibrary:
    """Selects and rotates eye animations per category."""

    def __init__(self, animations_by_category: Mapping[str, List[EyeAnimation]] | None = None) -> None:
        self.animations_by_category = dict(animations_by_category or ANIMATIONS_BY_CATEGORY)
        self._next_index_by_category: Dict[str, int] = {}

    def next_animation(self, category: str) -> EyeAnimation:
        normalized_category = category.strip().lower() or "other"
        animations = self.animations_by_category.get(
            normalized_category,
            self.animations_by_category["other"],
        )
        next_index = self._next_index_by_category.get(normalized_category, 0)
        animation = animations[next_index % len(animations)]
        self._next_index_by_category[normalized_category] = next_index + 1
        return animation


class EyeAnimationRunner:
    """Runs the selected authored eye pattern once at natural speed."""

    def __init__(self, servo_controller: ServoController, step_seconds: float = 0.04) -> None:
        self.servo_controller = servo_controller
        self.step_seconds = step_seconds

    def run_once(
        self,
        animation: EyeAnimation,
        stop_event: threading.Event,
    ) -> None:
        current_pose = dict(NEUTRAL_FACE)
        for animation_frame in animation.frames:
            if stop_event.is_set():
                break
            current_pose = self._run_frame(current_pose, animation_frame, stop_event)

        self.servo_controller.set_many(NEUTRAL_FACE)

    def _run_frame(
        self,
        current_pose: Dict[ServoName, int],
        animation_frame: AnimationFrame,
        stop_event: threading.Event,
    ) -> Dict[ServoName, int]:
        target_pose = dict(current_pose)
        target_pose.update(animation_frame.targets)

        if not animation_frame.interpolate or animation_frame.duration_seconds <= self.step_seconds:
            self.servo_controller.set_many(target_pose)
            self._sleep_with_stop(animation_frame.duration_seconds, stop_event)
            return target_pose

        step_count = max(1, math.ceil(animation_frame.duration_seconds / self.step_seconds))
        for step_index in range(1, step_count + 1):
            if stop_event.is_set():
                return target_pose

            progress = step_index / step_count
            eased = self._smoothstep(progress)
            pose = {
                servo_name: int(round(
                    start_angle + (target_pose[servo_name] - start_angle) * eased
                ))
                for servo_name, start_angle in current_pose.items()
            }
            self.servo_controller.set_many(pose)
            if stop_event.wait(timeout=animation_frame.duration_seconds / step_count):
                return target_pose

        return target_pose

    @staticmethod
    def _smoothstep(progress: float) -> float:
        progress = max(0.0, min(1.0, progress))
        return progress * progress * (3.0 - 2.0 * progress)

    @staticmethod
    def _sleep_with_stop(duration_seconds: float, stop_event: threading.Event) -> None:
        end_time = time.monotonic() + duration_seconds
        while time.monotonic() < end_time:
            if stop_event.wait(timeout=0.02):
                return
