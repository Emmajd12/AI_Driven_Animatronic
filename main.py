import argparse
import importlib
from typing import Sequence


COMMAND_MODULES = {
    "train": "scripts.train",
    "evaluate": "scripts.evaluate",
    "predict": "scripts.predict",
    "chat": "scripts.chat",
    "animatronic-predict": "scripts.animatronic_predict",
    "animatronic-chat": "scripts.animatronic_chat",
    "animatronic-demo": "demo_animatronic",
    "serial-ports": "scripts.serial_ports",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run chatbot project scripts."
    )
    parser.add_argument(
        "command",
        choices=sorted(COMMAND_MODULES),
        help="Script to run.",
    )
    parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help="Arguments passed to the selected script.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    module = importlib.import_module(COMMAND_MODULES[args.command])
    module.main(args.script_args)


if __name__ == "__main__":
    main()
