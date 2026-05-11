import sys

from scripts.animatronic_chat import main


if __name__ == "__main__":
    main(["--arduino", *sys.argv[1:]])
