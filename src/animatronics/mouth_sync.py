from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping, Optional

from src.animatronics.servo_interface import MOUTH, ServoController


@dataclass(frozen=True)
class MouthSyncConfig:
    smoothing_factor: float
    attack_factor: float
    release_factor: float
    update_interval_seconds: float
    amplitude_floor: float
    amplitude_ceiling: float
    deadband_angle: float
    max_angle_step: float

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "MouthSyncConfig":
        return cls(
            smoothing_factor=float(values["smoothing_factor"]),
            attack_factor=float(values["attack_factor"]),
            release_factor=float(values["release_factor"]),
            update_interval_seconds=float(values["update_interval_seconds"]),
            amplitude_floor=float(values["amplitude_floor"]),
            amplitude_ceiling=float(values["amplitude_ceiling"]),
            deadband_angle=float(values["deadband_angle"]),
            max_angle_step=float(values["max_angle_step"]),
        )


class MouthSync:
    """Convert audio amplitude into protected mouth servo motion."""

    def __init__(
        self,
        servo_controller: ServoController,
        config: MouthSyncConfig,
        mouth_min_angle: int,
        mouth_max_angle: int,
        mouth_neutral_angle: int,
        mouth_open_angle: int,
        mouth_closed_angle: int,
        print_debug: bool = False,
    ) -> None:
        self.servo_controller = servo_controller
        self.config = config
        self.mouth_min_angle = mouth_min_angle
        self.mouth_max_angle = mouth_max_angle
        self.mouth_neutral_angle = mouth_neutral_angle
        self.mouth_open_angle = mouth_open_angle
        self.mouth_closed_angle = mouth_closed_angle
        self.print_debug = print_debug

        self._smoothed_amplitude = 0.0
        self._last_angle = float(mouth_neutral_angle)
        self._last_update_time = 0.0

    def reset(self) -> None:
        self._smoothed_amplitude = 0.0
        self._last_angle = float(self.mouth_neutral_angle)
        self._last_update_time = 0.0
        self.servo_controller.set_servo_angle(MOUTH, self.mouth_neutral_angle)

    def handle_amplitude(self, amplitude: float, timestamp: Optional[float] = None) -> None:
        now = timestamp if timestamp is not None else time.monotonic()
        if now - self._last_update_time < self.config.update_interval_seconds:
            return

        normalized = self._normalize_amplitude(amplitude)
        smoothing = (
            self.config.attack_factor
            if normalized > self._smoothed_amplitude
            else self.config.release_factor
        )
        if smoothing <= 0.0:
            smoothing = self.config.smoothing_factor

        self._smoothed_amplitude += smoothing * (normalized - self._smoothed_amplitude)
        target_angle = self._amplitude_to_angle(self._smoothed_amplitude)
        protected_angle = self._limit_angle_step(target_angle)

        if abs(protected_angle - self._last_angle) < self.config.deadband_angle:
            return

        self.servo_controller.set_servo_angle(MOUTH, protected_angle)
        self._last_angle = protected_angle
        self._last_update_time = now

        if self.print_debug:
            print(
                "[mouth-sync] "
                f"amp={amplitude:.4f} normalized={normalized:.3f} "
                f"smooth={self._smoothed_amplitude:.3f} angle={protected_angle:.1f}"
            )

    def close_mouth(self) -> None:
        self.servo_controller.set_servo_angle(MOUTH, self.mouth_neutral_angle)
        self._last_angle = float(self.mouth_neutral_angle)

    def _normalize_amplitude(self, amplitude: float) -> float:
        floor = self.config.amplitude_floor
        ceiling = max(self.config.amplitude_ceiling, floor + 0.001)
        clipped = max(floor, min(ceiling, abs(float(amplitude))))
        return (clipped - floor) / (ceiling - floor)

    def _amplitude_to_angle(self, normalized: float) -> float:
        # Use the calibrated open/closed endpoints, not the safety min/max.
        # This keeps mouth tuning clear even if a future linkage opens at the
        # higher angle instead of the lower angle.
        return self.mouth_closed_angle + normalized * (self.mouth_open_angle - self.mouth_closed_angle)

    def _limit_angle_step(self, target_angle: float) -> float:
        step = target_angle - self._last_angle
        max_step = max(0.1, self.config.max_angle_step)

        if step > max_step:
            return self._last_angle + max_step
        if step < -max_step:
            return self._last_angle - max_step
        return target_angle
