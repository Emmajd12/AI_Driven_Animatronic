from __future__ import annotations

import threading
import time
from typing import Mapping, Optional

from src.animatronics.servo_interface import (
    EYE_H,
    LID_L,
    LID_R,
    MOUTH,
    ServoCalibration,
    ServoController,
    ServoName,
)

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pragma: no cover - depends on optional hardware package
    serial = None
    list_ports = None


SERVO_TO_PROTOCOL = {
    EYE_H: "EYE_H",
    LID_L: "LID_L",
    LID_R: "LID_R",
    MOUTH: "MOUTH",
}


class ArduinoSerialController(ServoController):
    """USB serial servo backend for the Arduino Uno sketch."""

    def __init__(
        self,
        calibrations: Mapping[ServoName, ServoCalibration],
        port: str,
        baud_rate: int,
        timeout: float,
        print_commands: bool = False,
    ) -> None:
        super().__init__(calibrations)
        if serial is None:
            raise RuntimeError("pyserial is required for Arduino mode. Run: pip install pyserial")

        self.print_commands = print_commands
        self._write_lock = threading.Lock()
        self._disabled_by_serial_error = False
        try:
            self.serial_connection = serial.Serial(port=port, baudrate=baud_rate, timeout=timeout)
        except serial.SerialException as exc:
            available_ports = list_serial_ports()
            port_lines = "\n".join(f"  - {item}" for item in available_ports) or "  none found"
            raise RuntimeError(
                f"Could not open Arduino serial port {port!r}: {exc}\n\n"
                "On Windows, this usually means the Arduino IDE Serial Monitor, "
                "Arduino IDE upload process, or another Python process is already "
                "using the port. Close anything connected to the port, unplug/replug "
                "the Arduino, then retry.\n\n"
                "Available serial ports:\n"
                f"{port_lines}\n\n"
                "You can override the port with: --port COM4"
            ) from exc

        time.sleep(2.0)
        self.center_all()

    def set_servo_angle(self, servo_name: ServoName, angle: float) -> None:
        if self._disabled_by_serial_error:
            return

        safe_angle = self.safe_angle(servo_name, angle)

        if not self.should_send_angle(servo_name, safe_angle):
            return

        command_name: Optional[str] = SERVO_TO_PROTOCOL.get(servo_name)
        if command_name is None:
            raise ValueError(f"Unknown servo: {servo_name}")

        message = f"{command_name}:{safe_angle}\n"
        with self._write_lock:
            try:
                self.serial_connection.write(message.encode("ascii"))
            except serial.SerialException as exc:
                self._disable_after_serial_error(exc)
                return

        self.current_angles[servo_name] = safe_angle

        if self.print_commands:
            print(f"[serial] {message.strip()}")

    def close(self) -> None:
        try:
            if not self._disabled_by_serial_error:
                self.center_all()
        finally:
            self.serial_connection.close()

    def _disable_after_serial_error(self, exc: Exception) -> None:
        self._disabled_by_serial_error = True
        print(
            "[serial] Arduino write failed; disabling servo commands for this run. "
            "This usually means the Arduino reset, disconnected, or lost power. "
            f"Original error: {exc}"
        )


def list_serial_ports() -> list[str]:
    if list_ports is None:
        return []

    return [
        f"{port.device} - {port.description}"
        for port in list_ports.comports()
    ]
