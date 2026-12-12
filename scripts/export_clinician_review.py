"""Convenience wrapper: `python scripts/export_clinician_review.py ...`."""
from clinical_kb_grounding.cli import app

if __name__ == "__main__":
    app(["export-review-packet"])
