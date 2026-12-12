"""Convenience wrapper: `python scripts/grade.py ...`."""
from clinical_kb_grounding.cli import app

if __name__ == "__main__":
    app(["grade"])
