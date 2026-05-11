from __future__ import annotations

from typing import Optional

from config import (
    ANIMATRONICS_BAUD_RATE,
    ANIMATRONICS_MOCK,
    ANIMATRONICS_PRINT_COMMANDS,
    ANIMATRONICS_SERIAL_PORT,
    ANIMATRONICS_SERIAL_TIMEOUT,
    LIVE_TTS,
    MOUTH_SYNC,
    SERVO_CALIBRATION,
)
from src.animatronics.arduino_serial_controller import ArduinoSerialController
from src.animatronics.eye_animations import EyeAnimationLibrary, EyeAnimationRunner
from src.animatronics.live_tts_adapter import (
    LiveTTSConfig,
    Pyttsx3LiveTTSAdapter,
    Pyttsx3TemporaryFileTTSAdapter,
    SimulatedLiveTTSAdapter,
)
from src.animatronics.mock_servo_controller import MockServoController
from src.animatronics.mouth_sync import MouthSync, MouthSyncConfig
from src.animatronics.orchestrator import AnimatronicOrchestrator
from src.animatronics.servo_interface import MOUTH, ServoController, load_calibrations


class AnimatronicCatController:
    """High-level object used by command scripts after a chatbot response is selected."""

    def __init__(
        self,
        mock: bool = ANIMATRONICS_MOCK,
        simulate_tts: Optional[bool] = None,
        print_debug: bool = ANIMATRONICS_PRINT_COMMANDS,
        serial_port: Optional[str] = None,
        speech_start_delay_seconds: Optional[float] = None,
        mouth_start_delay_seconds: Optional[float] = None,
        use_live_audio_monitor: Optional[bool] = None,
    ) -> None:
        self.mock = mock
        self.print_debug = print_debug
        self.serial_port = serial_port or ANIMATRONICS_SERIAL_PORT
        self.calibrations = load_calibrations(SERVO_CALIBRATION)
        mouth_calibration = self.calibrations[MOUTH]
        raw_mouth_calibration = SERVO_CALIBRATION[MOUTH]
        mouth_open_angle = int(raw_mouth_calibration["open"])
        mouth_closed_angle = int(raw_mouth_calibration["closed"])
        for label, angle in (("open", mouth_open_angle), ("closed", mouth_closed_angle)):
            if not mouth_calibration.minimum <= angle <= mouth_calibration.maximum:
                raise ValueError(
                    f"Mouth {label} angle {angle} must be between "
                    f"min {mouth_calibration.minimum} and max {mouth_calibration.maximum}."
                )

        self.servo_controller = self._build_servo_controller()

        mouth_sync = MouthSync(
            servo_controller=self.servo_controller,
            config=MouthSyncConfig.from_dict(MOUTH_SYNC),
            mouth_min_angle=mouth_calibration.minimum,
            mouth_max_angle=mouth_calibration.maximum,
            mouth_neutral_angle=mouth_calibration.neutral,
            mouth_open_angle=mouth_open_angle,
            mouth_closed_angle=mouth_closed_angle,
            print_debug=print_debug,
        )

        use_simulated_tts = False if simulate_tts is None else simulate_tts
        live_tts_settings = dict(LIVE_TTS)
        if speech_start_delay_seconds is not None:
            live_tts_settings["speech_start_delay_seconds"] = speech_start_delay_seconds
        if mouth_start_delay_seconds is not None:
            live_tts_settings["mouth_start_delay_seconds"] = mouth_start_delay_seconds
        if use_live_audio_monitor is not None:
            live_tts_settings["use_live_audio_monitor"] = use_live_audio_monitor

        tts_adapter = (
            SimulatedLiveTTSAdapter()
            if use_simulated_tts
            else self._build_real_tts_adapter(LiveTTSConfig.from_dict(live_tts_settings))
        )

        self.orchestrator = AnimatronicOrchestrator(
            eye_library=EyeAnimationLibrary(),
            eye_runner=EyeAnimationRunner(self.servo_controller),
            mouth_sync=mouth_sync,
            tts_adapter=tts_adapter,
            print_debug=print_debug,
        )

    def speak_response(self, response_text: str, category: str) -> None:
        self.orchestrator.speak_response(response_text=response_text, category=category)

    def prepare_response(self, response_text: str) -> None:
        self.orchestrator.prepare_response(response_text)

    def close(self) -> None:
        self.servo_controller.close()

    def _build_servo_controller(self) -> ServoController:
        if self.mock:
            return MockServoController(
                calibrations=self.calibrations,
                print_commands=self.print_debug,
            )

        return ArduinoSerialController(
            calibrations=self.calibrations,
            port=self.serial_port,
            baud_rate=ANIMATRONICS_BAUD_RATE,
            timeout=ANIMATRONICS_SERIAL_TIMEOUT,
            print_commands=self.print_debug,
        )

    def _build_real_tts_adapter(self, config: LiveTTSConfig):
        if config.use_live_audio_monitor:
            return Pyttsx3LiveTTSAdapter(config)

        return Pyttsx3TemporaryFileTTSAdapter(config)
