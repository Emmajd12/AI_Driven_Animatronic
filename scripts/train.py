import argparse
from typing import Sequence

from src.chatbot_runtime import train_models


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train models and evaluate them.")
    parser.parse_args(argv)
    train_models()
