import argparse
from typing import Sequence

from src.animatronics.arduino_serial_controller import list_serial_ports


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="List serial ports visible to Python.")
    parser.parse_args(argv)

    ports = list_serial_ports()
    if not ports:
        print("No serial ports found.")
        return

    print("Available serial ports:")
    for port in ports:
        print(f"  - {port}")
