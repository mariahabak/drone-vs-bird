"""Entry point: ``python -m dronebird <command>``. No logic here (see ``dronebird/cli.py``)."""
from dronebird.cli import CommandLine

if __name__ == "__main__":
    CommandLine().main()
