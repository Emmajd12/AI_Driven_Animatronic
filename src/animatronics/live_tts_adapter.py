from __future__ import annotations

import math
import os
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

import numpy as np

from src.text_to_speech import TextToSpeech

AmplitudeCallback = Callable[[float], None]


@dataclass(frozen=True)
class LiveTTSConfig:
    rate: int
    volume: float
    voice_index: int
    use_live_audio_monitor: bool
    audio_device: Optional[object]
    sample_rate: int
    block_size: int
    speech_start_delay_seconds: float
    mouth_start_delay_seconds: float
    pre_roll_amplitude: float
    normalize_generated_envelope: bool
    generated_envelope_reference_percentile: float
    generated_envelope_target_ceiling: float
    max_generated_envelope_gain: float
    speech_onset_threshold_ratio: float
    speech_onset_min_amplitude: float
    mouth_onset_boost_seconds: float

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "LiveTTSConfig":
        return cls(
            rate=int(values["rate"]),
            volume=float(values["volume"]),
            voice_index=int(values["voice_index"]),
            use_live_audio_monitor=bool(values.get("use_live_audio_monitor", False)),
            audio_device=values.get("audio_device"),
            sample_rate=int(values["sample_rate"]),
            block_size=int(values["block_size"]),
            speech_start_delay_seconds=float(values.get("speech_start_delay_seconds", 0.0)),
            mouth_start_delay_seconds=float(values.get("mouth_start_delay_seconds", 0.0)),
            pre_roll_amplitude=float(values.get("pre_roll_amplitude", 0.11)),
            normalize_generated_envelope=bool(values.get("normalize_generated_envelope", True)),
            generated_envelope_reference_percentile=float(
                values.get("generated_envelope_reference_percentile", 92.0)
            ),
            generated_envelope_target_ceiling=float(values.get("generated_envelope_target_ceiling", 0.18)),
            max_generated_envelope_gain=float(values.get("max_generated_envelope_gain", 3.0)),
            speech_onset_threshold_ratio=float(values.get("speech_onset_threshold_ratio", 0.03)),
            speech_onset_min_amplitude=float(values.get("speech_onset_min_amplitude", 0.002)),
            mouth_onset_boost_seconds=float(values.get("mouth_onset_boost_seconds", 0.16)),
        )


def estimate_speech_duration_seconds(text: str, words_per_minute: float) -> float:
    words = [word for word in text.split() if word]
    spoken_seconds = len(words) / max(words_per_minute / 60.0, 0.1)
    punctuation_pause = 0.15 * sum(text.count(mark) for mark in ".!?;:")
    return max(1.0, spoken_seconds + punctuation_pause)


class LiveAudioAmplitudeMonitor:
    """Reads live audio frames and reports RMS amplitude; it never writes audio."""

    def __init__(
        self,
        callback: AmplitudeCallback,
        device: Optional[object],
        sample_rate: int,
        block_size: int,
    ) -> None:
        self.callback = callback
        self.device = device
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="audio-amplitude-monitor", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=1.0)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            print("[live-tts] sounddevice is not installed; live mouth audio capture is unavailable.")
            self._ready_event.set()
            return

        def audio_callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
            if status:
                print(f"[live-tts] audio status: {status}")
            samples = np.asarray(indata, dtype=np.float32)
            rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
            self.callback(rms)

        try:
            with sd.InputStream(
                device=self.device,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                dtype="float32",
                latency="low",
                callback=audio_callback,
            ):
                self._ready_event.set()
                while not self._stop_event.wait(timeout=0.05):
                    pass
        except Exception as exc:
            self._ready_event.set()
            print(f"[live-tts] audio capture error: {exc}")
            print("[live-tts] Set LIVE_TTS['audio_device'] to a mic or loopback/monitor input.")


class Pyttsx3LiveTTSAdapter:
    """
    Speaks with the existing pyttsx3 backend while a live input/loopback stream
    reports amplitude to the mouth controller. Audio stays in memory only.
    """

    def __init__(self, config: LiveTTSConfig) -> None:
        self.config = config
        self.tts = TextToSpeech(
            rate=config.rate,
            volume=config.volume,
            voice_index=config.voice_index,
        )

    def prepare(self, text: str) -> None:
        return

    def speak(self, text: str, amplitude_callback: AmplitudeCallback) -> None:
        monitor = LiveAudioAmplitudeMonitor(
            callback=amplitude_callback,
            device=self.config.audio_device,
            sample_rate=self.config.sample_rate,
            block_size=self.config.block_size,
        )
        monitor.start()
        try:
            self._run_pre_roll(amplitude_callback)
            self.tts.speak(text)
        finally:
            monitor.stop()

    def estimate_duration_seconds(self, text: str) -> float:
        return estimate_speech_duration_seconds(text, self.config.rate)

    def _run_pre_roll(self, amplitude_callback: AmplitudeCallback) -> None:
        delay_seconds = max(0.0, self.config.speech_start_delay_seconds)
        if delay_seconds <= 0.0:
            return

        start_time = time.monotonic()
        interval_seconds = 0.02

        while time.monotonic() - start_time < delay_seconds:
            elapsed = time.monotonic() - start_time
            phase = elapsed / max(delay_seconds, 0.001)
            envelope = 0.35 + 0.65 * min(1.0, phase * 2.0)
            amplitude_callback(self.config.pre_roll_amplitude * envelope)
            time.sleep(interval_seconds)


class Pyttsx3TemporaryFileTTSAdapter:
    """
    Generates one temporary audio file per response, analyzes it, plays it once,
    and deletes it. The file is never reused for future responses.
    """

    def __init__(self, config: LiveTTSConfig) -> None:
        self.config = config
        self.tts = TextToSpeech(
            rate=config.rate,
            volume=config.volume,
            voice_index=config.voice_index,
        )
        self._prepared_text: Optional[str] = None
        self._prepared_path: Optional[Path] = None
        self._prepared_samples: Optional[np.ndarray] = None
        self._prepared_sample_rate: Optional[int] = None
        self._prepared_envelope: Optional[list[float]] = None
        self._prepared_frame_duration: Optional[float] = None

    def prepare(self, text: str) -> None:
        self._prepare_audio(text)

    def speak(self, text: str, amplitude_callback: AmplitudeCallback) -> None:
        if not text:
            return

        self._prepare_audio(text)
        temp_path = self._required_prepared_path()
        try:
            self._play_with_mouth_schedule(
                samples=self._required_prepared_samples(),
                sample_rate=self._required_prepared_sample_rate(),
                envelope=self._required_prepared_envelope(),
                frame_duration=self._required_prepared_frame_duration(),
                amplitude_callback=amplitude_callback,
                fallback_path=temp_path,
            )
        finally:
            self._delete_temp_file(temp_path)
            self._clear_prepared_audio()

    def estimate_duration_seconds(self, text: str) -> float:
        self._prepare_audio(text)
        samples = self._required_prepared_samples()
        sample_rate = self._required_prepared_sample_rate()
        return max(1.0, len(samples) / float(sample_rate))

    def _prepare_audio(self, text: str) -> None:
        if self._prepared_text == text and self._prepared_path is not None:
            return

        self._clear_prepared_audio()
        temp_path = self._create_temp_wav_path()
        self._generate_speech_file(text, temp_path)
        samples, sample_rate, envelope, frame_duration = self._load_and_analyze_wav(temp_path)

        self._prepared_text = text
        self._prepared_path = temp_path
        self._prepared_samples = samples
        self._prepared_sample_rate = sample_rate
        self._prepared_envelope = envelope
        self._prepared_frame_duration = frame_duration

    def _clear_prepared_audio(self) -> None:
        if self._prepared_path is not None:
            self._delete_temp_file(self._prepared_path)

        self._prepared_text = None
        self._prepared_path = None
        self._prepared_samples = None
        self._prepared_sample_rate = None
        self._prepared_envelope = None
        self._prepared_frame_duration = None

    def _required_prepared_path(self) -> Path:
        if self._prepared_path is None:
            raise RuntimeError("Temporary speech audio was not prepared.")
        return self._prepared_path

    def _required_prepared_samples(self) -> np.ndarray:
        if self._prepared_samples is None:
            raise RuntimeError("Temporary speech samples were not prepared.")
        return self._prepared_samples

    def _required_prepared_sample_rate(self) -> int:
        if self._prepared_sample_rate is None:
            raise RuntimeError("Temporary speech sample rate was not prepared.")
        return self._prepared_sample_rate

    def _required_prepared_envelope(self) -> list[float]:
        if self._prepared_envelope is None:
            raise RuntimeError("Temporary speech envelope was not prepared.")
        return self._prepared_envelope

    def _required_prepared_frame_duration(self) -> float:
        if self._prepared_frame_duration is None:
            raise RuntimeError("Temporary speech frame duration was not prepared.")
        return self._prepared_frame_duration

    def _create_temp_wav_path(self) -> Path:
        handle = tempfile.NamedTemporaryFile(
            prefix="animatronic_response_",
            suffix=".wav",
            delete=False,
        )
        temp_path = Path(handle.name)
        handle.close()
        return temp_path

    def _generate_speech_file(self, text: str, path: Path) -> None:
        engine = self.tts._create_engine()
        try:
            engine.save_to_file(text, str(path))
            engine.runAndWait()
            engine.stop()
        finally:
            try:
                engine.stop()
            except Exception:
                pass

        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"TTS did not create a usable temporary audio file: {path}")

    def _load_and_analyze_wav(self, path: Path) -> tuple[np.ndarray, int, list[float], float]:
        with wave.open(str(path), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            channel_count = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frame_count = wav_file.getnframes()
            raw_audio = wav_file.readframes(frame_count)

        samples = self._decode_pcm(raw_audio, sample_width)
        if channel_count > 1:
            samples = samples.reshape(-1, channel_count).mean(axis=1)

        block_size = max(1, int(self.config.block_size))
        envelope = []
        for start in range(0, len(samples), block_size):
            block = samples[start:start + block_size]
            rms = float(np.sqrt(np.mean(np.square(block)))) if block.size else 0.0
            envelope.append(rms)

        frame_duration = block_size / float(sample_rate)
        envelope = self._condition_generated_envelope(envelope, frame_duration)
        return samples.astype(np.float32), sample_rate, envelope, frame_duration

    def _condition_generated_envelope(self, envelope: list[float], frame_duration: float) -> list[float]:
        """Normalize each generated response and help quiet openings articulate."""
        if not envelope:
            return envelope

        conditioned = [max(0.0, float(amplitude)) for amplitude in envelope]
        peak = max(conditioned)
        if peak <= 0.0:
            return conditioned

        onset_threshold = max(
            self.config.speech_onset_min_amplitude,
            peak * self.config.speech_onset_threshold_ratio,
        )
        speech_values = [amplitude for amplitude in conditioned if amplitude >= onset_threshold]

        if self.config.normalize_generated_envelope and speech_values:
            percentile = max(1.0, min(100.0, self.config.generated_envelope_reference_percentile))
            reference = float(np.percentile(np.asarray(speech_values, dtype=np.float32), percentile))
            if reference > 0.0:
                gain = self.config.generated_envelope_target_ceiling / reference
                gain = min(max(1.0, gain), max(1.0, self.config.max_generated_envelope_gain))
                conditioned = [amplitude * gain for amplitude in conditioned]

        onset_index = self._first_speech_frame(conditioned, onset_threshold)
        if onset_index is not None and self.config.mouth_onset_boost_seconds > 0.0:
            boost_frames = max(1, int(math.ceil(self.config.mouth_onset_boost_seconds / frame_duration)))
            stop_index = min(len(conditioned), onset_index + boost_frames)
            for index in range(onset_index, stop_index):
                conditioned[index] = max(conditioned[index], self.config.pre_roll_amplitude)

        return conditioned

    @staticmethod
    def _first_speech_frame(envelope: list[float], threshold: float) -> Optional[int]:
        for index, amplitude in enumerate(envelope):
            if amplitude >= threshold:
                return index
        return None

    def _decode_pcm(self, raw_audio: bytes, sample_width: int) -> np.ndarray:
        if sample_width == 1:
            unsigned = np.frombuffer(raw_audio, dtype=np.uint8)
            return (unsigned.astype(np.float32) - 128.0) / 128.0
        if sample_width == 2:
            signed = np.frombuffer(raw_audio, dtype=np.int16)
            return signed.astype(np.float32) / 32768.0
        if sample_width == 4:
            signed = np.frombuffer(raw_audio, dtype=np.int32)
            return signed.astype(np.float32) / 2147483648.0

        raise RuntimeError(f"Unsupported WAV sample width: {sample_width} bytes")

    def _play_with_mouth_schedule(
        self,
        samples: np.ndarray,
        sample_rate: int,
        envelope: list[float],
        frame_duration: float,
        amplitude_callback: AmplitudeCallback,
        fallback_path: Path,
    ) -> None:
        try:
            self._play_with_sounddevice_stream(
                samples=samples,
                sample_rate=sample_rate,
                envelope=envelope,
                frame_duration=frame_duration,
                amplitude_callback=amplitude_callback,
            )
        except Exception as exc:
            print(f"[temp-tts] sounddevice stream playback failed; trying Windows playback: {exc}")
            self._play_with_legacy_mouth_schedule(
                envelope=envelope,
                frame_duration=frame_duration,
                amplitude_callback=amplitude_callback,
                fallback_path=fallback_path,
            )

    def _play_with_sounddevice_stream(
        self,
        samples: np.ndarray,
        sample_rate: int,
        envelope: list[float],
        frame_duration: float,
        amplitude_callback: AmplitudeCallback,
    ) -> None:
        import sounddevice as sd

        stop_event = threading.Event()
        mouth_thread = threading.Thread(
            target=self._run_mouth_schedule,
            args=(
                envelope,
                frame_duration,
                amplitude_callback,
                stop_event,
                max(0.0, self.config.mouth_start_delay_seconds),
            ),
            name="temp-audio-mouth-schedule",
            daemon=True,
        )

        playback_samples = np.asarray(samples, dtype=np.float32)
        if playback_samples.ndim == 1:
            playback_samples = playback_samples.reshape(-1, 1)
        playback_samples = np.ascontiguousarray(playback_samples)

        lead_seconds = max(0.0, self.config.speech_start_delay_seconds)

        # Open the output stream before starting the mouth clock. This removes
        # most per-utterance device startup jitter, which was more noticeable in
        # chat mode where multiple responses reuse the same Python process.
        with sd.OutputStream(
            samplerate=sample_rate,
            channels=playback_samples.shape[1],
            dtype="float32",
            latency="low",
        ) as stream:
            mouth_thread.start()
            if lead_seconds > 0.0:
                time.sleep(lead_seconds)

            try:
                stream.write(playback_samples)
            finally:
                stop_event.set()
                mouth_thread.join(timeout=1.0)

    def _play_with_legacy_mouth_schedule(
        self,
        envelope: list[float],
        frame_duration: float,
        amplitude_callback: AmplitudeCallback,
        fallback_path: Path,
    ) -> None:
        stop_event = threading.Event()
        mouth_thread = threading.Thread(
            target=self._run_mouth_schedule,
            args=(
                envelope,
                frame_duration,
                amplitude_callback,
                stop_event,
                max(0.0, self.config.mouth_start_delay_seconds),
            ),
            name="temp-audio-mouth-schedule",
            daemon=True,
        )

        mouth_thread.start()
        lead_seconds = max(0.0, self.config.speech_start_delay_seconds)
        if lead_seconds > 0.0:
            time.sleep(lead_seconds)

        try:
            self._play_with_winsound(fallback_path)
        finally:
            stop_event.set()
            mouth_thread.join(timeout=1.0)

    def _run_mouth_schedule(
        self,
        envelope: list[float],
        frame_duration: float,
        amplitude_callback: AmplitudeCallback,
        stop_event: threading.Event,
        initial_delay_seconds: float = 0.0,
    ) -> None:
        if initial_delay_seconds > 0.0 and stop_event.wait(timeout=initial_delay_seconds):
            return

        start_time = time.monotonic()
        for index, amplitude in enumerate(envelope):
            if stop_event.is_set():
                return

            target_time = start_time + index * frame_duration
            sleep_time = target_time - time.monotonic()
            if sleep_time > 0.0 and stop_event.wait(timeout=sleep_time):
                return

            amplitude_callback(amplitude)

    def _play_with_winsound(self, path: Path) -> None:
        try:
            import winsound
        except ImportError as exc:
            raise RuntimeError("No audio playback backend is available.") from exc

        winsound.PlaySound(str(path), winsound.SND_FILENAME)

    def _delete_temp_file(self, path: Path) -> None:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"[temp-tts] Could not delete temporary audio file {path}: {exc}")


class SimulatedLiveTTSAdapter:
    """
    Demo adapter that produces live in-memory chunks without audio files.

    It is useful for proving orchestration, smoothing, and servo safety when no
    speaker, microphone, loopback device, or Arduino is attached.
    """

    def __init__(self, words_per_second: float = 2.5, frame_rate: float = 25.0) -> None:
        self.words_per_second = words_per_second
        self.frame_rate = frame_rate

    def prepare(self, text: str) -> None:
        return

    def speak(self, text: str, amplitude_callback: AmplitudeCallback) -> None:
        words = [word for word in text.split() if word]
        total_seconds = max(1.0, len(words) / self.words_per_second)
        frame_count = max(1, int(total_seconds * self.frame_rate))
        frame_duration = 1.0 / self.frame_rate

        print(f"[sim-tts] Speaking in simulation: {text}")
        for amplitude in self._amplitudes(frame_count):
            amplitude_callback(amplitude)
            time.sleep(frame_duration)

    def estimate_duration_seconds(self, text: str) -> float:
        words = [word for word in text.split() if word]
        return max(1.0, len(words) / self.words_per_second)

    def _amplitudes(self, frame_count: int) -> Iterable[float]:
        for index in range(frame_count):
            phase = index / max(1, frame_count - 1)
            speech_shape = 0.5 + 0.5 * math.sin(phase * math.pi * 8.0)
            syllable_pulse = 0.5 + 0.5 * math.sin(phase * math.pi * 31.0)
            pause = 0.0 if index % 17 in {0, 1, 2} else 1.0
            yield 0.02 + pause * (0.03 + 0.12 * speech_shape * syllable_pulse)
