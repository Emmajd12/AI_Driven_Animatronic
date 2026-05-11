from __future__ import annotations

import threading
from typing import Protocol

from src.animatronics.eye_animations import EyeAnimationLibrary, EyeAnimationRunner
from src.animatronics.mouth_sync import MouthSync


class LiveTTSAdapter(Protocol):
    def prepare(self, text: str) -> None:
        ...

    def speak(self, text: str, amplitude_callback) -> None:  # noqa: ANN001
        ...


class AnimatronicOrchestrator:
    """Coordinates eye animation and mouth sync for one chatbot response."""

    def __init__(
        self,
        eye_library: EyeAnimationLibrary,
        eye_runner: EyeAnimationRunner,
        mouth_sync: MouthSync,
        tts_adapter: LiveTTSAdapter,
        print_debug: bool = False,
    ) -> None:
        self.eye_library = eye_library
        self.eye_runner = eye_runner
        self.mouth_sync = mouth_sync
        self.tts_adapter = tts_adapter
        self.print_debug = print_debug

    def speak_response(self, response_text: str, category: str) -> None:
        animation = self.eye_library.next_animation(category)
        stop_eyes = threading.Event()
        eye_thread = threading.Thread(
            target=self.eye_runner.run_once,
            args=(animation, stop_eyes),
            name="eye-animation",
            daemon=True,
        )

        if self.print_debug:
            print(f"[animatronics] category={category}")
            print(f"[animatronics] eye_animation={animation.name}")

        self.mouth_sync.reset()
        eye_thread.start()
        try:
            self.tts_adapter.speak(response_text, self.mouth_sync.handle_amplitude)
        except Exception:
            stop_eyes.set()
            eye_thread.join(timeout=1.0)
            self.mouth_sync.close_mouth()
            raise

        self.mouth_sync.close_mouth()
        eye_thread.join()

    def prepare_response(self, response_text: str) -> None:
        self.tts_adapter.prepare(response_text)
