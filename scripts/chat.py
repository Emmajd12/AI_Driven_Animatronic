import argparse
from typing import Sequence

from src.chatbot_runtime import load_or_train_model, speak_with_existing_tts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start an interactive chat session.")
    parser.add_argument("--no-tts", action="store_true", help="Print only; do not speak.")
    args = parser.parse_args(argv)

    model = load_or_train_model()
    model.reset_history()

    print("\nInteractive chat mode")
    print("Type 'quit' to stop.\n")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break

        result = model.predict(user_text, update_history=True)
        print(f"Category: {result.category}")
        print(f"Bot: {result.response}\n")

        if not args.no_tts:
            speak_with_existing_tts(result.response)
