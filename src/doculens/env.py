"""Loading ``.env`` from the repository root, without overriding the shell.

A key already exported in the environment always wins. That ordering is the
whole point: a developer who runs ``GROQ_API_KEY=... doculens llm-check`` to
try a different key must not be silently overridden by a stale ``.env``, and
CI, which sets variables properly, must not be affected by a file that happened
to be left in the tree.

This is a deliberately minimal parser rather than ``python-dotenv``. Loading
``.env`` has to work on a plain ``pip install -e .``, because ``llm-check`` is
the first thing someone runs after setting a key, and making that depend on an
optional extra would be a worse trade than forty lines of parsing. The subset
supported is the one ``.env.example`` documents: ``KEY=value`` with optional
``export``, optional quotes, ``#`` comments and blank lines.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

ENV_FILENAME = ".env"
EXAMPLE_FILENAME = ".env.example"


def parse_env(text: str) -> dict[str, str]:
    """Parse the contents of a ``.env`` file.

    Args:
        text: The file contents.

    Returns:
        The declared ``name -> value`` pairs, in file order. Malformed lines
        are skipped rather than raising: a broken ``.env`` must not stop the
        CLI from starting and reporting a missing key properly.
    """
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, separator, value = line.partition("=")
        if not separator:
            continue
        name = name.strip()
        if not name or not name.replace("_", "").isalnum():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        else:
            # Strip a trailing inline comment only on unquoted values, so a
            # value that legitimately contains '#' inside quotes survives.
            value = value.split(" #", 1)[0].rstrip()
        values[name] = value
    return values


def load_dotenv(root: Path | None = None, override: bool = False) -> dict[str, str]:
    """Load ``.env`` from the repository root into the process environment.

    Args:
        root: Directory holding ``.env``. Defaults to the repository root
            inferred from this file's location.
        override: Whether a value in the file may replace one already set in
            the environment. False by default, and should stay that way
            outside tests.

    Returns:
        The variables this call actually set, for logging. Names only are
        safe to log; values are not and are never logged here.
    """
    base = root if root is not None else Path(__file__).resolve().parents[2]
    path = base / ENV_FILENAME
    if not path.is_file():
        return {}
    try:
        declared = parse_env(path.read_text(encoding="utf-8"))
    except OSError as exc:
        logger.warning("could not read %s: %s", path, exc)
        return {}

    applied: dict[str, str] = {}
    skipped: list[str] = []
    for name, value in declared.items():
        if not override and name in os.environ:
            skipped.append(name)
            continue
        if not value:
            # An empty assignment is a placeholder, as in .env.example. Setting
            # it would mask a real value and turn "unset" into "set but blank",
            # which fails later and further from the cause.
            continue
        os.environ[name] = value
        applied[name] = value

    if applied:
        logger.debug("loaded %s from %s", ", ".join(sorted(applied)), path)
    if skipped:
        logger.debug(
            "kept existing environment values for %s (the shell wins over %s)",
            ", ".join(sorted(skipped)),
            ENV_FILENAME,
        )
    return applied
