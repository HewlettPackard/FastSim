"""Tests for the command-line interface (scheduler/main.py)."""
import pytest

from main import parse_arguments


def test_offline_mode_requires_output():
    with pytest.raises(SystemExit):
        parse_arguments(["sim.yaml"])


def test_offline_mode_with_output():
    assert parse_arguments(["sim.yaml", "--output", "r.pkl"]).output == "r.pkl"


def test_serve_mode_does_not_require_output():
    assert parse_arguments(["sim.yaml", "--serve"]).serve
