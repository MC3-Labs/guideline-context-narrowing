"""Thin wrappers so the CLI entry points work as console scripts."""
from .cli import app


def build_index() -> None:
    app(["build-index"])


def run_arm() -> None:
    app(["run-arm"])


def grade() -> None:
    app(["grade"])
