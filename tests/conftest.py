import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Import the app the same way `python app/main.py` does: with server/app on the path.
sys.path.insert(0, os.path.join(ROOT, "server", "app"))

FIXTURES = os.path.join(ROOT, "tests", "fixtures")


def fixture_bytes(name: str) -> bytes:
    with open(os.path.join(FIXTURES, name), "rb") as f:
        return f.read()
