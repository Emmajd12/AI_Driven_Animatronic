import argparse
from typing import Sequence

from src.chatbot_runtime import evaluate_saved_models


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print saved evaluation metrics.")
    parser.parse_args(argv)
    evaluate_saved_models()
