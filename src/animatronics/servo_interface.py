from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Mapping

from config import SERVO_COMMAND_DEADBAND

ServoName = str

EYE_H: ServoName = "eye_h"
LID_L: ServoName = "lid_l"
LID_R: ServoName = "lid_r"
MOUTH: ServoName = "mouth"
ALL_SERVOS = (EYE_H, LID_L, LID_R, MOUTH)


@dataclass(frozen=True)
class ServoCalibration:
    minimum: int
    maximum: int
    neutral: int
    invert: bool = False

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "ServoCalibration":
        minimum = int(values["min"])
        maximum = int(values["max"])
        neutral = int(values["neutral"])
        if minimum > maximum:
            raise ValueError(
                "Servo calibration min must be numerically lower than max. "
                "Use open/closed to describe the mechanism endpoints."
            )
        if not minimum <= neutral <= maximum:
            raise ValueError(
                f"Servo neutral angle {neutral} must be between min {minimum} and max {maximum}."
            )
        return cls(
            minimum=minimum,
            maximum=maximum,
            neutral=neutral,
            invert=bool(values.get("invert", False)),
        )

    def clamp(self, angle: float) -> int:
        angle_int = int(round(angle))
        return max(self.minimum, min(self.maximum, angle_int))

    def apply(self, angle: float) -> int:
        clamped = self.clamp(angle)
        if not self.invert:
            return clamped

        distance_from_min = clamped - self.minimum
        return self.maximum - distance_from_min


def load_calibrations(raw_values: Mapping[str, Mapping[str, object]]) -> Dict[ServoName, ServoCalibration]:
    return {
        servo_name: ServoCalibration.from_dict(raw_values[servo_name])
        for servo_name in ALL_SERVOS
    }


class ServoController(ABC):
    """Common interface for mock and real servo backends."""

    def __init__(self, calibrations: Mapping[ServoName, ServoCalibration]) -> None:
        self.calibrations = dict(calibrations)
        self.current_angles: Dict[ServoName, int] = {
            servo_name: calibration.neutral
            for servo_name, calibration in self.calibrations.items()
        }

    def safe_angle(self, servo_name: ServoName, angle: float) -> int:
        if servo_name not in self.calibrations:
            raise ValueError(f"Unknown servo: {servo_name}")

        return self.calibrations[servo_name].apply(angle)

    def should_send_angle(self, servo_name: ServoName, safe_angle: int) -> bool:
        previous = self.current_angles.get(servo_name)
        if previous is None:
            return True

        deadband = int(SERVO_COMMAND_DEADBAND.get(servo_name, 0))
        return abs(safe_angle - previous) > deadband

    def neutral_positions(self) -> Dict[ServoName, int]:
        return {
            servo_name: calibration.neutral
            for servo_name, calibration in self.calibrations.items()
        }

    @abstractmethod
    def set_servo_angle(self, servo_name: ServoName, angle: float) -> None:
        """Move one servo to a safe, calibrated target angle."""

    def set_many(self, angles: Mapping[ServoName, float]) -> None:
        for servo_name, angle in angles.items():
            self.set_servo_angle(servo_name, angle)

    def center_all(self) -> None:
        self.set_many(self.neutral_positions())

    def close(self) -> None:
        """Release hardware resources if the backend owns any."""
