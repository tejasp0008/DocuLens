"""Checking that a justification is actually supported by what was retrieved.

A model asked to justify a decision will produce a citation whether or not it
has one. Two failures matter and they are different:

**A fabricated rule id.** The justification cites ``POL-099``, which either
does not exist or was never retrieved. The model has reasoned from a rule it
did not read.

**A fabricated quote.** The rule id is real and was retrieved, but the quoted
span is not in that clause's text — paraphrased, merged from two clauses, or
invented outright. The citation points somewhere real and says something the
source does not.

Both are checked against the retrieved set rather than against the whole
corpus, and that is deliberate. A decision is only grounded if it rests on
evidence the pipeline actually put in front of it; a citation that happens to
name a real clause the retriever never returned is a lucky guess, and treating
it as grounded would hide a retrieval failure behind a plausible answer.

Quote matching ignores whitespace and case and nothing else. It does not
normalise digits, punctuation or wording, because the whole value of a quote is
that it is verbatim: a check loose enough to accept a paraphrase would accept
"cover begins the day the premium is paid" as a quotation of POL-001, which
says the opposite of POL-002.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")

MIN_QUOTE_CHARS = 12
"""Shorter spans are rejected as unverifiable rather than accepted.

"shall" appears in most of the corpus, so a three-word quote can be "found" in
a dozen clauses and proves nothing about which one was read.
"""


def normalise_quote(text: str) -> str:
    """Collapse whitespace and case for verbatim matching.

    Args:
        text: The text to normalise.

    Returns:
        The normalised text.
    """
    return _WHITESPACE.sub(" ", text).strip().casefold()


class Citation(BaseModel):
    """One claim that a named rule says something.

    Attributes:
        clause_id: The rule identifier cited, e.g. ``POL-017``.
        quote: The span the justification says appears in that clause.
    """

    model_config = ConfigDict(frozen=True)

    clause_id: str
    quote: str = ""


class Violation(BaseModel):
    """One way a justification failed its check.

    Attributes:
        kind: ``unretrieved_rule``, ``unknown_rule``, ``quote_not_found`` or
            ``quote_too_short``.
        clause_id: The rule the violation concerns.
        detail: What specifically was wrong, for a log or a report.
    """

    model_config = ConfigDict(frozen=True)

    kind: str
    clause_id: str
    detail: str


class GroundednessReport(BaseModel):
    """The result of checking a justification.

    Attributes:
        n_citations: How many citations were checked.
        n_grounded: How many passed every check.
        violations: Every failure found, not just the first.
        score: Share of citations that are grounded, in ``[0, 1]``. A
            justification with no citations at all scores **0.0**, not 1.0:
            citing nothing is not the same as citing correctly, and the
            opposite convention would score an unsupported answer perfect.
    """

    model_config = ConfigDict(frozen=True)

    n_citations: int
    n_grounded: int
    violations: tuple[Violation, ...] = ()
    score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0

    @property
    def grounded(self) -> bool:
        """Whether every citation checked out and there was at least one."""
        return self.n_citations > 0 and not self.violations


def check_citations(
    citations: Sequence[Citation],
    retrieved: Sequence[str],
    corpus: Mapping[str, str],
    *,
    min_quote_chars: int = MIN_QUOTE_CHARS,
) -> GroundednessReport:
    """Check every citation against the retrieved set and the corpus text.

    Args:
        citations: What the justification claims.
        retrieved: Clause ids the retriever actually returned for this query.
        corpus: ``clause_id -> clause text`` for the whole corpus, used to
            tell "cited a clause that does not exist" from "cited a real
            clause that was never retrieved".
        min_quote_chars: Shortest quote considered verifiable.

    Returns:
        The report, carrying a score and every violation.
    """
    retrieved_set = set(retrieved)
    violations: list[Violation] = []
    grounded = 0

    for citation in citations:
        clause_id = citation.clause_id.strip()
        problems: list[Violation] = []

        if clause_id not in corpus:
            problems.append(
                Violation(
                    kind="unknown_rule",
                    clause_id=clause_id,
                    detail=f"{clause_id!r} is not a clause in the corpus",
                )
            )
        elif clause_id not in retrieved_set:
            problems.append(
                Violation(
                    kind="unretrieved_rule",
                    clause_id=clause_id,
                    detail=(
                        f"{clause_id} exists but was not retrieved for this query; "
                        f"retrieved: {sorted(retrieved_set)}"
                    ),
                )
            )

        quote = citation.quote.strip()
        if quote and clause_id in corpus:
            if len(quote) < min_quote_chars:
                problems.append(
                    Violation(
                        kind="quote_too_short",
                        clause_id=clause_id,
                        detail=(
                            f"quote is {len(quote)} characters, under the "
                            f"{min_quote_chars}-character floor, so it cannot identify a source"
                        ),
                    )
                )
            elif normalise_quote(quote) not in normalise_quote(corpus[clause_id]):
                problems.append(
                    Violation(
                        kind="quote_not_found",
                        clause_id=clause_id,
                        detail=f"{quote!r} does not appear in {clause_id}",
                    )
                )

        if problems:
            violations.extend(problems)
        else:
            grounded += 1

    total = len(citations)
    return GroundednessReport(
        n_citations=total,
        n_grounded=grounded,
        violations=tuple(violations),
        score=(grounded / total) if total else 0.0,
    )


def extract_citations(text: str) -> list[Citation]:
    """Pull ``POL-nnn`` and ``KYC-nnn`` references out of free text.

    A convenience for checking a justification that was not produced as
    structured output. It finds rule ids only, never quotes, so a report built
    from it can catch a fabricated *rule* and says nothing about quotes — which
    is exactly why the agent is required to emit structured citations instead.

    Args:
        text: The justification text.

    Returns:
        One citation per distinct rule id, in order of first appearance.
    """
    seen: dict[str, None] = {}
    for match in re.finditer(r"\b(?:POL|KYC)-\d{3}\b", text):
        seen.setdefault(match.group(0), None)
    return [Citation(clause_id=clause_id) for clause_id in seen]
