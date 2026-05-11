import argparse
from typing import Sequence

from scripts.animatronic_common import (
    add_animatronic_args,
    build_controller,
    speak_animatronic_response,
)
from src.chatbot_runtime import load_or_train_model


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start an animatronic interactive chat session.")
    add_animatronic_args(parser)
    args = parser.parse_args(argv)

    model = load_or_train_model()
    model.reset_history()
    controller = build_controller(args)

    print("\nAnimatronic interactive chat mode")
    print("Type 'quit' to stop.\n")

    try:
        while True:
            user_text = input("You: ").strip()
            if user_text.lower() in {"quit", "exit"}:
                print("Goodbye.")
                break

            result = model.predict(user_text, update_history=True)
            print(f"Category: {result.category}")
            print(f"Bot: {result.response}\n")
            speak_animatronic_response(controller, result)
    finally:
        controller.close()
