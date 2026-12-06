"""The YAML-configured claim decision engine.

The engine owns no policy of its own. Rules, their outcomes, their messages and
the order outcomes resolve in all come from ``configs/rules.yaml``; this module
only runs the named checks and resolves what fired.

Resolution is by declared precedence, which defaults to ESCALATE over REJECT
over ACCEPT. ESCALATE outranking REJECT is the project's safety rule: a bundle
whose identity is ambiguous or whose paperwork is unreadable has not been
shown to be rejectable either, so it goes to a human rather than being refused
automatically.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from doculens.rules.checks import RuleCheckError, get_check
from doculens.rules.models import BundleVerdict, ClaimBundle, Decision, RuleHit

logger = logging.getLogger(__name__)

DEFAULT_PRECEDENCE: tuple[Decision, ...] = (Decision.ESCALATE, Decision.REJECT, Decision.ACCEPT)
"""Outcome order used when the config does not declare one."""


class RuleConfigError(ValueError):
    """Raised when the rules file is malformed."""


@dataclass(frozen=True)
class RuleSpec:
    """One declared rule.

    Attributes:
        rule_id: Clause identifier such as ``POL-017``; must resolve to a
            clause in the RAG corpus.
        check: Name of the registered check that detects this condition.
        outcome: What this rule asks for when it fires.
        message: Human-readable explanation recorded on the hit.
        params: Parameters passed to the check.
    """

    rule_id: str
    check: str
    outcome: Decision
    message: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuleSet:
    """A validated set of rules and the order their outcomes resolve in."""

    rules: tuple[RuleSpec, ...]
    precedence: tuple[Decision, ...] = DEFAULT_PRECEDENCE
    source: Path | None = None

    @property
    def rule_ids(self) -> tuple[str, ...]:
        """Return every clause id referenced by this rule set, sorted."""
        return tuple(sorted({rule.rule_id for rule in self.rules}))


def load_rules(path: str | Path) -> RuleSet:
    """Load and validate the rules file.

    Args:
        path: Path of the YAML rules file.

    Returns:
        The validated rule set.

    Raises:
        RuleConfigError: If the file is missing, malformed, declares an unknown
            outcome, or references a check that is not registered.
    """
    rules_path = Path(path)
    if not rules_path.is_file():
        raise RuleConfigError(f"rules file not found: {rules_path}")
    raw = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise RuleConfigError(f"{rules_path}: top level must be a mapping")

    declared = raw.get("rules")
    if not isinstance(declared, Sequence) or not declared:
        raise RuleConfigError(f"{rules_path}: 'rules' must be a non-empty list")

    specs: list[RuleSpec] = []
    seen: set[str] = set()
    for index, entry in enumerate(declared):
        where = f"{rules_path}: rules[{index}]"
        if not isinstance(entry, Mapping):
            raise RuleConfigError(f"{where} must be a mapping")
        for key in ("id", "check", "outcome", "message"):
            if key not in entry:
                raise RuleConfigError(f"{where} is missing {key!r}")
        rule_id = str(entry["id"])
        if rule_id in seen:
            raise RuleConfigError(f"{where}: duplicate rule id {rule_id!r}")
        seen.add(rule_id)
        try:
            outcome = Decision(str(entry["outcome"]).upper())
        except ValueError as exc:
            raise RuleConfigError(
                f"{where}: outcome must be one of {[d.value for d in Decision]}"
            ) from exc
        try:
            get_check(str(entry["check"]))
        except RuleCheckError as exc:
            raise RuleConfigError(f"{where}: {exc}") from exc
        params = entry.get("params") or {}
        if not isinstance(params, Mapping):
            raise RuleConfigError(f"{where}: 'params' must be a mapping")
        specs.append(
            RuleSpec(
                rule_id=rule_id,
                check=str(entry["check"]),
                outcome=outcome,
                message=str(entry["message"]),
                params=dict(params),
            )
        )

    precedence = _parse_precedence(raw.get("precedence"), rules_path)
    logger.info("loaded %d rules from %s", len(specs), rules_path)
    return RuleSet(rules=tuple(specs), precedence=precedence, source=rules_path)


def _parse_precedence(raw: Any, where: Path) -> tuple[Decision, ...]:
    """Parse the declared outcome precedence.

    Args:
        raw: The ``precedence`` value from the file, possibly ``None``.
        where: Rules file path, for error messages.

    Returns:
        The precedence order, defaulting to :data:`DEFAULT_PRECEDENCE`.

    Raises:
        RuleConfigError: If declared but not a permutation of the decisions.
    """
    if raw is None:
        return DEFAULT_PRECEDENCE
    if not isinstance(raw, Sequence) or isinstance(raw, str):
        raise RuleConfigError(f"{where}: 'precedence' must be a list")
    try:
        order = tuple(Decision(str(value).upper()) for value in raw)
    except ValueError as exc:
        raise RuleConfigError(f"{where}: 'precedence' names an unknown decision") from exc
    if set(order) != set(Decision) or len(order) != len(set(Decision)):
        raise RuleConfigError(
            f"{where}: 'precedence' must list each of {[d.value for d in Decision]} exactly once"
        )
    return order


@dataclass(frozen=True)
class RuleEngine:
    """Evaluates claim bundles against a rule set."""

    rules: RuleSet

    @classmethod
    def from_path(cls, path: str | Path) -> RuleEngine:
        """Build an engine from a rules file.

        Args:
            path: Path of the YAML rules file.

        Returns:
            The configured engine.
        """
        return cls(rules=load_rules(path))

    @property
    def name(self) -> str:
        """Return the engine label recorded on every verdict."""
        source = self.rules.source.name if self.rules.source else "inline"
        return f"rules:{source}"

    def evaluate(
        self, bundle: ClaimBundle, seen_claim_numbers: Iterable[str] = ()
    ) -> BundleVerdict:
        """Decide one bundle.

        Args:
            bundle: The bundle to decide.
            seen_claim_numbers: Claim numbers already submitted, used by the
                duplicate-claim rule. Supplied by the caller because the engine
                holds no state of its own.

        Returns:
            The verdict, carrying every hit and the ids that determined the
            decision.
        """
        history = tuple(seen_claim_numbers)
        hits: list[RuleHit] = []
        for spec in self.rules.rules:
            params = dict(spec.params)
            if "seen_claim_numbers" not in params:
                params["seen_claim_numbers"] = history
            evidence = get_check(spec.check)(bundle, params)
            if evidence is None:
                continue
            hits.append(
                RuleHit(
                    rule_id=spec.rule_id,
                    check=spec.check,
                    outcome=spec.outcome,
                    message=spec.message,
                    evidence=tuple(evidence),
                )
            )

        decision = Decision.ACCEPT
        for candidate in self.rules.precedence:
            if candidate is Decision.ACCEPT:
                break
            if any(hit.outcome is candidate for hit in hits):
                decision = candidate
                break

        deciding = tuple(sorted({hit.rule_id for hit in hits if hit.outcome is decision}))
        return BundleVerdict(
            bundle_id=bundle.bundle_id,
            decision=decision,
            rule_ids=deciding,
            hits=tuple(hits),
            engine=self.name,
        )
