from __future__ import annotations

from typing import Mapping

from src.animatronics.servo_interface import ServoCalibration, ServoController, ServoName


class MockServoController(ServoController):
    """Servo backend for demos and development without physical hardware."""

    def __init__(
        self,
        calibrations: Mapping[ServoName, ServoCalibration],
        print_commands: bool = True,
    ) -> None:
        super().__init__(calibrations)
        self.print_commands = print_commands

    def set_servo_angle(self, servo_name: ServoName, angle: float) -> None:
        safe_angle = self.safe_angle(servo_name, angle)

        if not self.should_send_angle(servo_name, safe_angle):
            return

        self.current_angles[servo_name] = safe_angle
        if self.print_commands:
            print(f"[mock-servo] {servo_name.upper()}:{safe_angle}")
