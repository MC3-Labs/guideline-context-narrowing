"""Convenience wrapper: `python scripts/build_index.py ...`."""
from clinical_kb_grounding.cli import app

if __name__ == "__main__":
    app(["build-index"])
