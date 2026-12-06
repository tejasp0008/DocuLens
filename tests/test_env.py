"""Loading ``.env``, and the rule that the shell always wins."""

from __future__ import annotations

import os

import pytest

from doculens.env import load_dotenv, parse_env

KEY = "DOCULENS_TEST_KEY"
OTHER = "DOCULENS_TEST_OTHER"


@pytest.fixture(autouse=True)
def _clean_environment():
    """Remove the test variables before and after each test."""
    for name in (KEY, OTHER):
        os.environ.pop(name, None)
    yield
    for name in (KEY, OTHER):
        os.environ.pop(name, None)


def test_a_value_in_dotenv_is_picked_up(tmp_path):
    (tmp_path / ".env").write_text(f"{KEY}=from-file\n", encoding="utf-8")

    applied = load_dotenv(tmp_path)

    assert os.environ[KEY] == "from-file"
    assert applied == {KEY: "from-file"}


def test_an_existing_environment_variable_takes_precedence(tmp_path):
    """The shell wins.

    Someone running `GROQ_API_KEY=... doculens llm-check` to try a different
    key must not be silently overridden by a stale `.env`, and CI, which sets
    variables properly, must be unaffected by a file left in the tree.
    """
    os.environ[KEY] = "from-shell"
    (tmp_path / ".env").write_text(f"{KEY}=from-file\n", encoding="utf-8")

    applied = load_dotenv(tmp_path)

    assert os.environ[KEY] == "from-shell"
    assert applied == {}


def test_override_is_available_but_off_by_default(tmp_path):
    os.environ[KEY] = "from-shell"
    (tmp_path / ".env").write_text(f"{KEY}=from-file\n", encoding="utf-8")

    load_dotenv(tmp_path, override=True)

    assert os.environ[KEY] == "from-file"


def test_a_blank_assignment_does_not_set_an_empty_value(tmp_path):
    """`.env.example` ships `GROQ_API_KEY=` and must not mask a real key.

    Setting it would turn "unset" into "set but blank", which fails later and
    further from the cause.
    """
    (tmp_path / ".env").write_text(f"{KEY}=\n", encoding="utf-8")

    load_dotenv(tmp_path)

    assert KEY not in os.environ


def test_a_missing_file_is_not_an_error(tmp_path):
    assert load_dotenv(tmp_path) == {}


def test_several_variables_load_together(tmp_path):
    (tmp_path / ".env").write_text(f"{KEY}=one\n{OTHER}=two\n", encoding="utf-8")
    load_dotenv(tmp_path)
    assert os.environ[KEY] == "one"
    assert os.environ[OTHER] == "two"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("A=1", {"A": "1"}),
        ("export A=1", {"A": "1"}),
        ('A="quoted value"', {"A": "quoted value"}),
        ("A='single'", {"A": "single"}),
        ("A=value # trailing comment", {"A": "value"}),
        ('A="has # inside"', {"A": "has # inside"}),
        ("  A = spaced  ", {"A": "spaced"}),
        ("# comment", {}),
        ("", {}),
        ("no_equals_sign", {}),
        ("1BAD=x", {"1BAD": "x"}),
    ],
)
def test_parse_env_handles_the_documented_subset(line, expected):
    assert parse_env(line) == expected


def test_a_malformed_file_does_not_stop_startup(tmp_path):
    """A broken `.env` must not prevent the CLI reporting a missing key properly."""
    (tmp_path / ".env").write_text(
        f"this line is nonsense\n{KEY}=still-loaded\n!!!\n", encoding="utf-8"
    )

    load_dotenv(tmp_path)

    assert os.environ[KEY] == "still-loaded"


def test_the_committed_example_is_a_valid_placeholder_file():
    """`.env.example` must parse, and must not contain a real value."""
    from pathlib import Path

    example = Path(".env.example")
    assert example.is_file(), "a committed .env.example is part of the setup instructions"
    parsed = parse_env(example.read_text(encoding="utf-8"))
    assert "GROQ_API_KEY" in parsed
    assert all(value == "" for value in parsed.values()), "no real keys in the example file"


def test_dotenv_itself_is_not_committed():
    import subprocess
    from pathlib import Path

    tracked = subprocess.run(
        ["git", "ls-files", ".env"], capture_output=True, text=True, check=False
    )
    assert tracked.stdout.strip() == "", ".env must never be committed"
    assert Path(".gitignore").read_text(encoding="utf-8").find(".env") >= 0
