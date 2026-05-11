import argparse
from typing import Sequence

from src.animatronics import AnimatronicCatController


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the animatronic cat pipeline in mock mode.")
    parser.add_argument("--text", default="Hello there. You may approach, but only because I am feeling generous.")
    parser.add_argument("--category", default="greeting")
    args = parser.parse_args(argv)

    controller = AnimatronicCatController(mock=True, simulate_tts=True, print_debug=True)
    try:
        print(f"[demo] selected_category={args.category}")
        controller.speak_response(args.text, args.category)
    finally:
        controller.close()


if __name__ == "__main__":
    main()
