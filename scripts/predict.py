import argparse
from typing import Sequence

from src.chatbot_runtime import predict_once, print_prediction, speak_with_existing_tts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict one response for one input.")
    parser.add_argument("--text", required=True, help="Input text to classify.")
    parser.add_argument("--no-tts", action="store_true", help="Print only; do not speak.")
    args = parser.parse_args(argv)

    result = predict_once(args.text, update_history=False)
    print_prediction(result)

    if not args.no_tts:
        speak_with_existing_tts(result.response)
