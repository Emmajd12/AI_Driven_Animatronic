import argparse
from typing import Sequence

from scripts.animatronic_common import (
    add_animatronic_args,
    build_controller,
    speak_animatronic_response,
)
from src.chatbot_runtime import predict_once, print_prediction


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict once and run animatronic response.")
    parser.add_argument("--text", required=True, help="Input text to classify.")
    add_animatronic_args(parser)
    args = parser.parse_args(argv)

    result = predict_once(args.text, update_history=False)
    print_prediction(result)

    controller = build_controller(args)
    try:
        speak_animatronic_response(controller, result)
    finally:
        controller.close()
