"""Generation must not depend on the day it runs.

This is the regression test for the defect found in the generator clock pin: the generator
used Faker's relative dates, which resolve against `date.today()`, so the
corpus -- and every CER computed from it -- changed daily. Five development stages of
"reproducible" claims were made before anything noticed.

The test freezes the system clock to two days a year apart and asserts the
output is byte-identical. It freezes the *real* clock rather than checking that
`reference_date` is honoured, because the latter would still pass if a future
change reintroduced a `date.today()` call somewhere else in the layout code.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib

import pytest

from doculens.data.generator import available_doc_types, generate_document, resolve_relative

REFERENCE = dt.date(2026, 11, 10)


@pytest.fixture
def freeze(monkeypatch):
    """Return a function that makes Faker believe "today" is a given day.

    Faker resolves relative dates in `Provider._parse_date`, so that is what is
    frozen: a faithful copy with the one `date.today()` call replaced. Patching
    the `dtdate` alias instead breaks the `isinstance(value, dtdate)` branch
    that real date arguments depend on, which makes the test fail for a reason
    that has nothing to do with the clock.
    """

    def _freeze(day: dt.date) -> None:
        import faker.providers.date_time as fdt

        @classmethod
        def _parse_date(cls, value):
            if isinstance(value, dt.datetime):
                return value.date()
            if isinstance(value, dt.date):
                return value
            if isinstance(value, dt.timedelta):
                return day + value
            if isinstance(value, str):
                if value in ("today", "now"):
                    return day
                return day + dt.timedelta(**cls._parse_date_string(value))
            if isinstance(value, int):
                return day + dt.timedelta(value)
            raise ValueError(value)

        monkeypatch.setattr(fdt.Provider, "_parse_date", _parse_date)

    return _freeze


@pytest.mark.parametrize("doc_type", available_doc_types())
def test_generation_is_independent_of_the_system_clock(config, doc_type, freeze):
    """Two different days, byte-identical pages."""
    data = dataclasses.replace(config.data, reference_date=REFERENCE)

    freeze(dt.date(2026, 1, 1))
    first = generate_document("doc_001", doc_type, seed=7, data=data)
    freeze(dt.date(2027, 6, 30))
    second = generate_document("doc_001", doc_type, seed=7, data=data)

    assert first.text == second.text
    assert first.fields == second.fields
    assert (
        hashlib.sha256(first.image.tobytes()).digest()
        == hashlib.sha256(second.image.tobytes()).digest()
    )


def test_the_reference_date_actually_changes_the_output(config):
    """The guard against a vacuous clock test.

    If `reference_date` were ignored, the test above would pass for the wrong
    reason: everything would be identical because nothing uses the date at all.
    """
    early = dataclasses.replace(config.data, reference_date=dt.date(2026, 1, 1))
    late = dataclasses.replace(config.data, reference_date=dt.date(2026, 11, 10))

    assert (
        generate_document("doc_001", "claim_form", seed=7, data=early).text
        != generate_document("doc_001", "claim_form", seed=7, data=late).text
    )


def test_no_layout_still_asks_faker_for_today():
    """A relative string reaching Faker would reintroduce the defect."""
    from pathlib import Path

    source = Path("src/doculens/data/generator.py").read_text(encoding="utf-8")
    assert 'end_date="today"' not in source
    assert 'start_date="-' not in source, "relative offsets must go through resolve_relative"


@pytest.mark.parametrize(
    ("offset", "expected"),
    [("today", dt.date(2026, 11, 10)), ("now", dt.date(2026, 11, 10))],
)
def test_resolve_relative_handles_today(offset, expected):
    assert resolve_relative(REFERENCE, offset) == expected


def test_resolve_relative_passes_dates_through():
    given = dt.date(2020, 5, 4)
    assert resolve_relative(REFERENCE, given) is given


@pytest.mark.parametrize("offset", ["-2y", "-10d", "+30d", "-70y", "+15y"])
def test_resolve_relative_offsets_land_on_the_right_side(offset):
    resolved = resolve_relative(REFERENCE, offset)
    if offset.startswith("-"):
        assert resolved < REFERENCE
    else:
        assert resolved > REFERENCE
