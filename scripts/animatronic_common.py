import argparse

from config import ANIMATRONICS_MOCK
from src.animatronics import AnimatronicCatController
from src.chatbot_runtime import speak_with_existing_tts
from src.models import PredictionResult


def add_animatronic_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--arduino",
        action="store_true",
        help="Send servo commands to the Arduino instead of the mock backend.",
    )
    parser.add_argument(
        "--simulate-tts",
        action="store_true",
        help="Use generated in-memory amplitude chunks instead of live pyttsx3 speech.",
    )
    parser.add_argument(
        "--live-audio",
        action="store_true",
        help="Use the older live mic/loopback amplitude monitor instead of temporary generated audio.",
    )
    parser.add_argument(
        "--port",
        help="Arduino serial port override, for example COM4.",
    )
    parser.add_argument(
        "--speech-delay",
        type=float,
        help="Delay speech/audio start in seconds so the mouth starts earlier, for example 0.08.",
    )
    parser.add_argument(
        "--mouth-delay",
        type=float,
        help="Delay mouth movement in seconds when the servo comes in too early, for example 0.08.",
    )
    parser.add_argument(
        "--print-commands",
        action="store_true",
        help="Print every servo command for debugging.",
    )


def build_controller(args: argparse.Namespace) -> AnimatronicCatController:
    return AnimatronicCatController(
        mock=ANIMATRONICS_MOCK and not args.arduino,
        simulate_tts=args.simulate_tts,
        serial_port=args.port,
        speech_start_delay_seconds=args.speech_delay,
        mouth_start_delay_seconds=args.mouth_delay,
        use_live_audio_monitor=args.live_audio,
        print_debug=args.print_commands,
    )


def speak_animatronic_response(
    controller: AnimatronicCatController,
    result: PredictionResult,
) -> None:
    try:
        controller.speak_response(result.response, result.category)
    except Exception as exc:
        print(f"Animatronics error; falling back to TTS only: {exc}")
        speak_with_existing_tts(result.response)
