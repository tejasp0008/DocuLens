"""Labelled claim bundles: several documents submitted together as one claim.

A bundle is the unit the decision engine acts on. Each one is built around a
known defect -- or deliberately around a *near miss* -- so its expected
decision and the clause ids that justify it are known **by construction**,
before any engine runs. The engine is then checked against those labels rather
than being used to produce them, which is the only way the labels can test it.

Twelve scenarios are generated. Seven exercise one rule each; one is clean; and
four are boundary cases that must **not** fire a rule -- an amount exactly at
the limit, a loss on the last day of cover, repair paperwork dated on the first
day of cover, and a name that differs only by word order and an honorific.
Those four are the ones that catch a rule written slightly too eagerly.

Every bundle is reproducible: its random state is derived from the CRC32 of
``(seed, bundle_id)``, so a bundle's content depends on its identifier and not
on how many bundles were generated before it.
"""

from __future__ import annotations

import json
import logging
import random
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from tqdm import tqdm

from doculens.config import BundlesConfig, Config
from doculens.data.corpus import derive_variant_rng
from doculens.data.degradations import apply_degradation
from doculens.data.generator import generate_document
from doculens.rules.checks import decisive_claim_amount
from doculens.rules.models import (
    DATE_FORMAT,
    ClaimBundle,
    Decision,
    DocumentKind,
    DocumentRecord,
    PolicyRecord,
)

logger = logging.getLogger(__name__)

BUNDLE_ID_WIDTH = 3
MANIFEST_COLUMNS = (
    "bundle_id",
    "scenario",
    "split",
    "expected_decision",
    "expected_rule_ids",
    "expected_deciding_rule_ids",
    "n_rules",
    "n_docs",
    "doc_kinds",
    "degradation",
    "level",
    "unreadable_docs",
    "claim_number",
    "policy_number",
    "directory",
)
"""Column order of the bundle manifest."""

_IDENTITY_KINDS = (DocumentKind.PAN_CARD, DocumentKind.DRIVING_LICENCE)
_POLICY_DAYS = 365


class BundleError(ValueError):
    """Raised when bundle generation is asked for something impossible."""


@dataclass(frozen=True)
class BuiltBundle:
    """A generated bundle with its label and the images to write.

    Attributes:
        bundle: The bundle itself.
        images: ``doc_id -> page image``, in bundle order.
        texts: ``doc_id -> ground-truth text``.
        scenario: Name of the scenario that built it.
        expected_decision: The decision the engine must reach.
        expected_rule_ids: Every clause id expected to fire, including rules
            whose outcome the precedence order did not act on. Empty for an
            ACCEPT, where no rule should fire at all.
        expected_deciding_rule_ids: The subset of ``expected_rule_ids`` whose
            outcome equals ``expected_decision`` -- the ids that actually
            justify it. Differs from ``expected_rule_ids`` only when rules of
            different severities fire together.
        degradation: Degradation applied to the images, ``none`` if clean.
        level: Severity of that degradation, 0 if clean.
    """

    bundle: ClaimBundle
    images: dict[str, np.ndarray]
    texts: dict[str, str]
    scenario: str
    expected_decision: Decision
    expected_rule_ids: tuple[str, ...]
    expected_deciding_rule_ids: tuple[str, ...] = ()
    degradation: str = "none"
    level: int = 0

    def __post_init__(self) -> None:
        """Default the deciding ids to every firing id for single-rule cases."""
        if not self.expected_deciding_rule_ids:
            object.__setattr__(self, "expected_deciding_rule_ids", self.expected_rule_ids)


def derive_bundle_seed(global_seed: int, bundle_id: str) -> int:
    """Derive a stable per-bundle seed.

    ``hash()`` is salted per process, so CRC32 is used instead, matching the
    corpus generator.

    Args:
        global_seed: The configured global seed.
        bundle_id: Bundle identifier.

    Returns:
        A seed unique to this bundle and stable across runs and machines.
    """
    return (int(global_seed) + int(zlib.crc32(bundle_id.encode("utf-8")))) % (2**31)


@dataclass(frozen=True)
class _Draft:
    """Working state while a scenario assembles its bundle."""

    bundle_id: str
    rng: random.Random
    config: Config
    submitted_on: date
    policy_start: date
    policy_end: date
    holder_name: str
    policy_number: str
    claim_number: str
    accident_date: date
    invoice_date: date


def _draft(bundle_id: str, config: Config) -> _Draft:
    """Build the common skeleton every scenario starts from.

    Dates are anchored to a fixed reference date rather than ``today`` so that
    regenerating the corpus next month does not change a single label.

    Args:
        bundle_id: Bundle identifier.
        config: Validated configuration.

    Returns:
        The draft state.
    """
    rng = random.Random(derive_bundle_seed(config.seed, bundle_id))
    submitted_on = config.bundles.reference_date - timedelta(days=rng.randint(0, 40))
    policy_start = submitted_on - timedelta(days=rng.randint(120, 300))
    policy_end = policy_start + timedelta(days=_POLICY_DAYS)
    accident_date = submitted_on - timedelta(days=rng.randint(6, 60))
    invoice_date = accident_date + timedelta(days=rng.randint(1, 5))
    first = rng.choice(("Aarav", "Vivaan", "Diya", "Ananya", "Kabir", "Meera", "Rohan", "Ishita"))
    last = rng.choice(("Saraf", "Nair", "Deshmukh", "Iyer", "Bhardwaj", "Khatri", "Dube", "Rao"))
    return _Draft(
        bundle_id=bundle_id,
        rng=rng,
        config=config,
        submitted_on=submitted_on,
        policy_start=policy_start,
        policy_end=policy_end,
        holder_name=f"{first} {last}",
        policy_number=f"POL-{rng.choice(('MH', 'KA', 'DL', 'TN', 'GJ'))}"
        f"-{policy_start.year}-{rng.randint(1, 999999):06d}",
        claim_number=f"CLM/{submitted_on.year}/{rng.randint(1, 9999999):07d}",
        accident_date=accident_date,
        invoice_date=invoice_date,
    )


def _make_document(
    draft: _Draft, index: int, kind: DocumentKind, overrides: Mapping[str, str]
) -> tuple[DocumentRecord, np.ndarray, str]:
    """Generate one document of a bundle.

    Args:
        draft: The bundle draft.
        index: Position in the bundle, used for the per-document seed.
        kind: Which layout to render.
        overrides: Field values forced so the bundle agrees with itself.

    Returns:
        ``(record, image, text)``.
    """
    doc_id = f"{draft.bundle_id}_d{index + 1}"
    document = generate_document(
        doc_id=doc_id,
        doc_type=kind.value,
        seed=derive_bundle_seed(draft.config.seed, doc_id),
        data=draft.config.data,
        overrides=overrides,
    )
    record = DocumentRecord(
        doc_id=doc_id,
        kind=kind,
        fields=document.fields,
        text=document.text,
        readable=True,
    )
    return record, document.image, document.text


def _claim_form_overrides(draft: _Draft, name: str | None = None) -> dict[str, str]:
    """Return the claim-form fields a bundle must control."""
    return {
        "policy_number": draft.policy_number,
        "claim_number": draft.claim_number,
        "insured_name": name or draft.holder_name,
        "accident_date": draft.accident_date.strftime(DATE_FORMAT),
        "claim_date": draft.submitted_on.strftime(DATE_FORMAT),
    }


def _invoice_overrides(
    draft: _Draft, name: str | None = None, invoice_date: date | None = None
) -> dict[str, str]:
    """Return the invoice fields a bundle must control."""
    return {
        "policy_number": draft.policy_number,
        "claim_number": draft.claim_number,
        "customer_name": name or draft.holder_name,
        "invoice_date": (invoice_date or draft.invoice_date).strftime(DATE_FORMAT),
    }


def _identity_overrides(draft: _Draft, name: str | None = None) -> dict[str, str]:
    """Return the identity-record fields a bundle must control."""
    return {"holder_name": (name or draft.holder_name).upper()}


def _assemble(
    draft: _Draft,
    parts: Sequence[tuple[DocumentKind, Mapping[str, str]]],
    sum_insured_multiplier: float,
    *,
    policy_end: date | None = None,
    policy_start: date | None = None,
    claim_number: str | None = None,
    unreadable_doc_index: int | None = None,
    split: str = "train",
) -> tuple[ClaimBundle, dict[str, np.ndarray], dict[str, str]]:
    """Generate the documents and wrap them in a bundle.

    Args:
        draft: The bundle draft.
        parts: The document kinds to render and the overrides for each.
        sum_insured_multiplier: Sum insured as a multiple of the largest amount
            appearing on the paperwork. Above 1 keeps the claim within the
            limit; below 1 puts it over.
        policy_end: Override for the policy end date.
        policy_start: Override for the policy start date.
        claim_number: Override for the bundle's claim number.
        unreadable_doc_index: Index of a document to mark unreadable.
        split: Dataset split to record on the bundle.

    Returns:
        ``(bundle, images, texts)``.
    """
    records: list[DocumentRecord] = []
    images: dict[str, np.ndarray] = {}
    texts: dict[str, str] = {}
    for index, (kind, overrides) in enumerate(parts):
        record, image, text = _make_document(draft, index, kind, overrides)
        if unreadable_doc_index is not None and index == unreadable_doc_index:
            record = record.model_copy(update={"readable": False})
        records.append(record)
        images[record.doc_id] = image
        texts[record.doc_id] = text

    # Use the same definition the limit rule uses, not the largest amount on
    # any document. A claim form stating more than the invoice would otherwise
    # let this build a bundle it believes breaches the limit while the rule,
    # which reads the invoice, disagrees.
    decisive = decisive_claim_amount(records)
    basis = decisive[2] if decisive is not None else 100_000.0
    sum_insured = round(basis * sum_insured_multiplier, 2)

    bundle = ClaimBundle(
        bundle_id=draft.bundle_id,
        claim_number=claim_number or draft.claim_number,
        policy=PolicyRecord(
            policy_number=draft.policy_number,
            holder_name=draft.holder_name,
            start_date=policy_start or draft.policy_start,
            end_date=policy_end or draft.policy_end,
            sum_insured_inr=max(sum_insured, 1.0),
            product="Private Car Comprehensive",
        ),
        documents=tuple(records),
        submitted_on=draft.submitted_on,
        split=split,
    )
    return bundle, images, texts


# --------------------------------------------------------------------------
# Scenarios. Each returns the bundle together with the label it was built to
# carry. Scenario names are stable: they appear in the manifest.
# --------------------------------------------------------------------------


def _scenario_clean(draft: _Draft) -> BuiltBundle:
    """A complete, consistent, in-force claim. Nothing should fire."""
    identity = draft.rng.choice(_IDENTITY_KINDS)
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
            (identity, _identity_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
    )
    return BuiltBundle(bundle, images, texts, "clean", Decision.ACCEPT, ())


def _scenario_missing_document(draft: _Draft) -> BuiltBundle:
    """The repairer's invoice was never submitted."""
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (draft.rng.choice(_IDENTITY_KINDS), _identity_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
    )
    return BuiltBundle(bundle, images, texts, "missing_document", Decision.ESCALATE, ("POL-021",))


def _scenario_expired_policy(draft: _Draft) -> BuiltBundle:
    """The loss happened after cover ended.

    The whole policy window is shifted back rather than only its end date:
    moving the end alone can place it before the start, which
    :class:`~doculens.rules.models.PolicyRecord` rejects as an impossible
    policy.
    """
    ended = draft.accident_date - timedelta(days=draft.rng.randint(5, 90))
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
        policy_start=ended - timedelta(days=_POLICY_DAYS),
        policy_end=ended,
    )
    return BuiltBundle(bundle, images, texts, "expired_policy", Decision.REJECT, ("POL-008",))


def _scenario_amount_above_limit(draft: _Draft) -> BuiltBundle:
    """The repair costs more than the policy's limit of indemnity.

    The limit is set below the invoice rather than the invoice inflated above
    the limit, so the invoice's own arithmetic stays internally consistent.
    """
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(0.25, 0.80),
    )
    return BuiltBundle(bundle, images, texts, "amount_above_limit", Decision.REJECT, ("POL-017",))


def _scenario_name_mismatch(draft: _Draft) -> BuiltBundle:
    """The identity record names a different person."""
    given = draft.rng.choice(("Pranav", "Sneha", "Yash"))
    family = draft.rng.choice(("Kulkarni", "Menon"))
    other = f"{given} {family}"
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
            (draft.rng.choice(_IDENTITY_KINDS), _identity_overrides(draft, other)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
    )
    return BuiltBundle(bundle, images, texts, "name_mismatch", Decision.ESCALATE, ("KYC-004",))


def _scenario_invoice_before_policy_start(draft: _Draft) -> BuiltBundle:
    """The repair was invoiced before cover began."""
    early = draft.policy_start - timedelta(days=draft.rng.randint(5, 120))
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft, invoice_date=early)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
    )
    return BuiltBundle(
        bundle, images, texts, "invoice_before_policy_start", Decision.REJECT, ("POL-011",)
    )


def _scenario_duplicate_claim(draft: _Draft) -> BuiltBundle:
    """A claim number already on the register is submitted again.

    The repeated number is recorded on the bundle; the generator collects it
    into the history the engine is given, so the duplicate is detected the same
    way it would be in production.
    """
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
    )
    return BuiltBundle(bundle, images, texts, "duplicate_claim", Decision.ESCALATE, ("POL-029",))


def _scenario_unreadable_document(draft: _Draft) -> BuiltBundle:
    """One page came back from the phone camera unusable."""
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
        unreadable_doc_index=1,
    )
    return BuiltBundle(
        bundle,
        images,
        texts,
        "unreadable_document",
        Decision.ESCALATE,
        ("KYC-012",),
        degradation="lowlight",
        level=3,
    )


def _scenario_limit_exact(draft: _Draft) -> BuiltBundle:
    """Boundary: the claim is exactly at the limit, so nothing should fire."""
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
        ],
        sum_insured_multiplier=1.0,
    )
    return BuiltBundle(bundle, images, texts, "limit_exact", Decision.ACCEPT, ())


def _scenario_expiry_same_day(draft: _Draft) -> BuiltBundle:
    """Boundary: the loss falls on the last day of cover."""
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
        policy_end=draft.accident_date,
    )
    return BuiltBundle(bundle, images, texts, "expiry_same_day", Decision.ACCEPT, ())


def _scenario_invoice_on_start_date(draft: _Draft) -> BuiltBundle:
    """Boundary: repair paperwork dated the first day of cover."""
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft, invoice_date=draft.policy_start)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
    )
    return BuiltBundle(bundle, images, texts, "invoice_on_start_date", Decision.ACCEPT, ())


def _scenario_name_reordered(draft: _Draft) -> BuiltBundle:
    """Boundary: the same name written surname-first, with an honorific.

    A name rule that compares strings rather than normalised word sets fires
    here, which would send a correct claim to a human for no reason.
    """
    first, last = draft.holder_name.split(" ", 1)
    reordered = f"Shri {last} {first}"
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft, name=reordered)),
            (draft.rng.choice(_IDENTITY_KINDS), _identity_overrides(draft, reordered)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
    )
    return BuiltBundle(bundle, images, texts, "name_reordered", Decision.ACCEPT, ())


# --------------------------------------------------------------------------
# Multi-rule scenarios. Two defects at once, which is what makes the precedence
# order observable: a bundle can be both rejectable and unresolvable, and the
# engine must prefer the human. The label carries every firing id as well as
# the subset that justifies the resolved decision.
# --------------------------------------------------------------------------


def _scenario_expired_and_name_mismatch(draft: _Draft) -> BuiltBundle:
    """Cover had ended *and* the identity document names someone else.

    POL-008 asks to reject, KYC-004 asks to escalate. Escalation wins: the
    claimant may not be the person entitled to claim at all, so rejecting on
    the expiry would be deciding the wrong question.
    """
    given = draft.rng.choice(("Pranav", "Sneha", "Yash"))
    family = draft.rng.choice(("Kulkarni", "Menon"))
    ended = draft.accident_date - timedelta(days=draft.rng.randint(5, 90))
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
            (draft.rng.choice(_IDENTITY_KINDS), _identity_overrides(draft, f"{given} {family}")),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
        policy_start=ended - timedelta(days=_POLICY_DAYS),
        policy_end=ended,
    )
    return BuiltBundle(
        bundle,
        images,
        texts,
        "expired_and_name_mismatch",
        Decision.ESCALATE,
        ("KYC-004", "POL-008"),
        expected_deciding_rule_ids=("KYC-004",),
    )


def _scenario_above_limit_and_duplicate(draft: _Draft) -> BuiltBundle:
    """The claim exceeds the limit *and* repeats a claim number.

    POL-017 asks to reject, POL-029 asks to escalate. The repeat may be a
    corrected resubmission of the same loss, so the amount question cannot be
    settled until a human establishes which claim this is.
    """
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(0.25, 0.80),
    )
    return BuiltBundle(
        bundle,
        images,
        texts,
        "above_limit_and_duplicate",
        Decision.ESCALATE,
        ("POL-017", "POL-029"),
        expected_deciding_rule_ids=("POL-029",),
    )


def _scenario_unreadable_and_expired(draft: _Draft) -> BuiltBundle:
    """A page is illegible *and* the policy had expired.

    The expiry is read from the policy master, not from the unreadable page, so
    POL-008 still fires. KYC-012 outranks it: a bundle whose paperwork cannot be
    read has not been shown to be rejectable on its contents.
    """
    ended = draft.accident_date - timedelta(days=draft.rng.randint(5, 90))
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (DocumentKind.INVOICE, _invoice_overrides(draft)),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
        policy_start=ended - timedelta(days=_POLICY_DAYS),
        policy_end=ended,
        unreadable_doc_index=1,
    )
    return BuiltBundle(
        bundle,
        images,
        texts,
        "unreadable_and_expired",
        Decision.ESCALATE,
        ("KYC-012", "POL-008"),
        expected_deciding_rule_ids=("KYC-012",),
        degradation="lowlight",
        level=3,
    )


def _scenario_expired_and_invoice_before_start(draft: _Draft) -> BuiltBundle:
    """Two rejections at once, so a REJECT can carry more than one citation.

    Both POL-008 and POL-011 ask to reject, so the decision is REJECT and both
    ids justify it. Without a case like this, every REJECT in the corpus would
    cite exactly one clause and a bug that drops extra citations would pass
    unnoticed.
    """
    ended = draft.accident_date - timedelta(days=draft.rng.randint(5, 60))
    start = ended - timedelta(days=_POLICY_DAYS)
    bundle, images, texts = _assemble(
        draft,
        [
            (DocumentKind.CLAIM_FORM, _claim_form_overrides(draft)),
            (
                DocumentKind.INVOICE,
                _invoice_overrides(draft, invoice_date=start - timedelta(days=30)),
            ),
        ],
        sum_insured_multiplier=draft.rng.uniform(1.6, 4.0),
        policy_start=start,
        policy_end=ended,
    )
    return BuiltBundle(
        bundle,
        images,
        texts,
        "expired_and_invoice_before_start",
        Decision.REJECT,
        ("POL-008", "POL-011"),
        expected_deciding_rule_ids=("POL-008", "POL-011"),
    )


SCENARIO_REGISTRY: dict[str, Callable[[_Draft], BuiltBundle]] = {
    "clean": _scenario_clean,
    "missing_document": _scenario_missing_document,
    "expired_policy": _scenario_expired_policy,
    "amount_above_limit": _scenario_amount_above_limit,
    "name_mismatch": _scenario_name_mismatch,
    "invoice_before_policy_start": _scenario_invoice_before_policy_start,
    "duplicate_claim": _scenario_duplicate_claim,
    "unreadable_document": _scenario_unreadable_document,
    "limit_exact": _scenario_limit_exact,
    "expiry_same_day": _scenario_expiry_same_day,
    "invoice_on_start_date": _scenario_invoice_on_start_date,
    "name_reordered": _scenario_name_reordered,
    "expired_and_name_mismatch": _scenario_expired_and_name_mismatch,
    "above_limit_and_duplicate": _scenario_above_limit_and_duplicate,
    "unreadable_and_expired": _scenario_unreadable_and_expired,
    "expired_and_invoice_before_start": _scenario_expired_and_invoice_before_start,
}
"""Scenario name to builder.

Ordered: single-rule scenarios, then boundary near misses, then multi-rule
scenarios. Bundles are assigned round-robin over this order, so the order
fixes which scenarios get the remainder when the count is not divisible."""


def available_scenarios() -> list[str]:
    """Return the scenario names in their declared order."""
    return list(SCENARIO_REGISTRY)


def build_bundle(bundle_id: str, scenario: str, config: Config) -> BuiltBundle:
    """Build one labelled bundle.

    Args:
        bundle_id: Identifier such as ``bundle_007``.
        scenario: A key of :data:`SCENARIO_REGISTRY`.
        config: Validated configuration.

    Returns:
        The built bundle and its label.

    Raises:
        BundleError: If the scenario is unknown.
    """
    if scenario not in SCENARIO_REGISTRY:
        raise BundleError(f"unknown scenario {scenario!r}; available: {available_scenarios()}")
    return SCENARIO_REGISTRY[scenario](_draft(bundle_id, config))


def assign_bundle_splits(scenarios: Sequence[str], bundles: BundlesConfig, seed: int) -> list[str]:
    """Assign each bundle to train/val/test, stratified by scenario.

    Stratifying matters here: with twelve scenarios and a few dozen bundles, an
    unstratified shuffle can leave a whole scenario out of the test split, and
    a rule with no test coverage is a rule nobody is measuring.

    Args:
        scenarios: The scenario of each bundle, in bundle order.
        bundles: Bundle configuration holding the split fractions.
        seed: Seed for the per-scenario shuffle.

    Returns:
        The split of each bundle, in bundle order.
    """
    by_scenario: dict[str, list[int]] = {}
    for index, scenario in enumerate(scenarios):
        by_scenario.setdefault(scenario, []).append(index)

    splits = ["train"] * len(scenarios)
    for scenario, indices in sorted(by_scenario.items()):
        shuffled = list(indices)
        random.Random(seed + zlib.crc32(scenario.encode("utf-8"))).shuffle(shuffled)
        total = len(shuffled)
        # Allocate by midpoint position rather than by rounding the counts.
        # Rounding collapses badly for small groups: with two bundles in a
        # scenario, round(0.2 * 2) is 0 and the validation split silently
        # disappears, which is how a scenario ends up measured nowhere.
        train_edge = bundles.split.train
        val_edge = train_edge + bundles.split.val
        for position, index in enumerate(shuffled):
            fraction = (position + 0.5) / total
            if fraction < train_edge:
                splits[index] = "train"
            elif fraction < val_edge:
                splits[index] = "val"
            else:
                splits[index] = "test"
    return splits


def _degradation_for(bundle_id: str, built: BuiltBundle, config: Config) -> tuple[str, int]:
    """Decide which degradation, if any, a bundle's pages were captured with.

    A scenario that needs a specific capture (the unreadable one) keeps it.
    Otherwise a configured share of bundles is degraded, chosen from the same
    registry v1 uses, with one degradation per bundle because one bundle is one
    capture session.

    Args:
        bundle_id: Bundle identifier.
        built: The built bundle, whose scenario may pin a degradation.
        config: Validated configuration.

    Returns:
        ``(degradation name, level)``; ``("none", 0)`` when clean.
    """
    if built.degradation != "none":
        return built.degradation, built.level
    rng = random.Random(derive_bundle_seed(config.seed ^ 0x5EED, bundle_id))
    if rng.random() >= config.bundles.degraded_share:
        return "none", 0
    name = rng.choice(sorted(config.degradations))
    return name, rng.choice(sorted(config.degradations[name].levels))


def _apply_capture(
    built: BuiltBundle, degradation: str, level: int, config: Config
) -> dict[str, np.ndarray]:
    """Apply a degradation to every page of a bundle.

    Args:
        built: The built bundle.
        degradation: Degradation name, or ``none``.
        level: Severity level.
        config: Validated configuration.

    Returns:
        ``doc_id -> image``, degraded where applicable.
    """
    if degradation == "none":
        return built.images
    params = config.degradations[degradation].params_for(level)
    degraded: dict[str, np.ndarray] = {}
    for doc_id, image in built.images.items():
        rng = derive_variant_rng(config.seed, doc_id, degradation, level)
        degraded[doc_id] = apply_degradation(degradation, image, rng, params)
    return degraded


def generate_bundles(
    config: Config, n_bundles: int | None = None, show_progress: bool = True
) -> pd.DataFrame:
    """Generate labelled bundles, write them to disk and return the manifest.

    Each bundle is written to ``data/bundles/<bundle_id>/`` as one PNG, TXT and
    JSON per document plus a ``bundle.json`` holding the validated
    :class:`~doculens.rules.models.ClaimBundle` and its label.

    Args:
        config: Validated configuration.
        n_bundles: Override for ``bundles.n_bundles``.
        show_progress: Whether to display a progress bar.

    Returns:
        The manifest, one row per bundle.

    Raises:
        BundleError: If fewer bundles are requested than there are scenarios,
            which would leave rules with no coverage at all.
    """
    count = int(n_bundles if n_bundles is not None else config.bundles.n_bundles)
    scenarios = available_scenarios()
    if count < len(scenarios):
        raise BundleError(
            f"n_bundles must be at least {len(scenarios)} so every scenario appears "
            f"at least once, got {count}"
        )

    config.paths.bundles_dir.mkdir(parents=True, exist_ok=True)
    bundle_ids = [f"bundle_{index + 1:0{BUNDLE_ID_WIDTH}d}" for index in range(count)]
    assigned = [scenarios[index % len(scenarios)] for index in range(count)]
    splits = assign_bundle_splits(assigned, config.bundles, config.seed)

    rows: list[dict[str, object]] = []
    # Claim numbers already on the register, so the duplicate rule has a
    # history to detect against. Built up in bundle order.
    register: list[str] = []
    iterator: object = list(zip(bundle_ids, assigned, splits, strict=True))
    if show_progress:
        iterator = tqdm(iterator, desc="generating bundles", unit="bundle")

    for bundle_id, scenario, split in iterator:  # type: ignore[assignment]
        built = build_bundle(bundle_id, scenario, config)
        claim_number = built.bundle.claim_number
        # Keyed on the rule rather than the scenario name, so every scenario
        # that expects POL-029 -- including the multi-rule ones -- gets a
        # number that is genuinely already on the register.
        expects_duplicate = "POL-029" in built.expected_rule_ids
        if expects_duplicate and register:
            claim_number = register[0]
        bundle = built.bundle.model_copy(update={"split": split, "claim_number": claim_number})
        if not expects_duplicate:
            register.append(claim_number)

        degradation, level = _degradation_for(bundle_id, built, config)
        images = _apply_capture(built, degradation, level, config)
        directory = config.paths.bundles_dir / bundle_id
        directory.mkdir(parents=True, exist_ok=True)

        records: list[DocumentRecord] = []
        for record in bundle.documents:
            png = directory / f"{record.doc_id}.png"
            PILImage.fromarray(images[record.doc_id]).save(png)
            (directory / f"{record.doc_id}.txt").write_text(
                built.texts[record.doc_id], encoding="utf-8"
            )
            (directory / f"{record.doc_id}.json").write_text(
                json.dumps(
                    {
                        "doc_id": record.doc_id,
                        "doc_type": record.kind.value,
                        "synthetic": True,
                        "fields": record.fields,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            records.append(
                record.model_copy(
                    update={
                        "degradation": degradation,
                        "level": level,
                        "image_path": str(png.relative_to(config.paths.root)),
                    }
                )
            )
        bundle = bundle.model_copy(update={"documents": tuple(records)})

        (directory / "bundle.json").write_text(
            json.dumps(
                {
                    "scenario": built.scenario,
                    "expected_decision": built.expected_decision.value,
                    "expected_rule_ids": list(built.expected_rule_ids),
                    "expected_deciding_rule_ids": list(built.expected_deciding_rule_ids),
                    "bundle": bundle.model_dump(mode="json"),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        rows.append(
            {
                "bundle_id": bundle_id,
                "scenario": built.scenario,
                "split": split,
                "expected_decision": built.expected_decision.value,
                "expected_rule_ids": ";".join(built.expected_rule_ids),
                "expected_deciding_rule_ids": ";".join(built.expected_deciding_rule_ids),
                "n_rules": len(built.expected_rule_ids),
                "n_docs": len(bundle.documents),
                "doc_kinds": ";".join(d.kind.value for d in bundle.documents),
                "degradation": degradation,
                "level": level,
                "unreadable_docs": sum(1 for d in bundle.documents if not d.readable),
                "claim_number": bundle.claim_number,
                "policy_number": bundle.policy.policy_number,
                "directory": str(directory.relative_to(config.paths.root)),
            }
        )

    manifest = pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
    manifest.to_csv(config.paths.manifest_bundles, index=False)
    logger.info(
        "generated %d bundles (%s) -> %s",
        len(manifest),
        ", ".join(
            f"{name}={count}"
            for name, count in manifest["expected_decision"].value_counts().sort_index().items()
        ),
        config.paths.bundles_dir,
    )
    return manifest


@dataclass(frozen=True)
class LoadedBundle:
    """A bundle read back from disk together with its label.

    Attributes:
        bundle: The validated bundle.
        expected_decision: The decision the engine must reach.
        expected_rule_ids: Every clause id expected to fire.
        expected_deciding_rule_ids: The ids that justify the decision.
        scenario: Name of the scenario that built it.
    """

    bundle: ClaimBundle
    expected_decision: Decision
    expected_rule_ids: tuple[str, ...]
    expected_deciding_rule_ids: tuple[str, ...]
    scenario: str


def load_bundle(directory: Path) -> LoadedBundle:
    """Load a written bundle and its label back from disk.

    Args:
        directory: The bundle directory holding ``bundle.json``.

    Returns:
        The bundle and its label.

    Raises:
        BundleError: If the bundle file is missing.
    """
    path = directory / "bundle.json"
    if not path.is_file():
        raise BundleError(f"no bundle.json in {directory}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_ids = tuple(payload["expected_rule_ids"])
    return LoadedBundle(
        bundle=ClaimBundle.model_validate(payload["bundle"]),
        expected_decision=Decision(payload["expected_decision"]),
        expected_rule_ids=expected_ids,
        expected_deciding_rule_ids=tuple(payload.get("expected_deciding_rule_ids") or expected_ids),
        scenario=str(payload["scenario"]),
    )


def claim_number_history(manifest: pd.DataFrame, upto_bundle_id: str) -> tuple[str, ...]:
    """Return the claim numbers on the register before a given bundle.

    Args:
        manifest: The bundle manifest.
        upto_bundle_id: The bundle about to be evaluated.

    Returns:
        Claim numbers of every earlier bundle, in manifest order.
    """
    history: list[str] = []
    for row in manifest.itertuples(index=False):
        if row.bundle_id == upto_bundle_id:
            break
        history.append(str(row.claim_number))
    return tuple(history)


def document_manifest(config: Config, split: str | None = None) -> pd.DataFrame:
    """Index the individual documents inside generated bundles.

    The degraded-corpus manifest covers the 60 standalone documents and the
    two layouts they use. The remaining three layouts -- ``pan_card``,
    ``driving_licence`` and ``repair_estimate`` -- only ever appear inside
    bundles, so extraction cannot be measured on them without an index of the
    bundle documents themselves. This builds one in the same shape the OCR
    harness already consumes, so the resumable comparison runs over bundle
    pages with no new harness.

    Each bundle carries one capture condition, applied to every page in it, so
    the ``degradation`` and ``level`` columns come from the bundle rather than
    from the filename.

    Args:
        config: Validated configuration.
        split: Keep only this split, or ``None`` for all of them.

    Returns:
        One row per bundle document, with ``doc_id``, ``doc_type``, ``split``,
        ``degradation``, ``level``, ``image``, ``txt``, ``json`` and
        ``bundle_id``. ``image``, ``txt`` and ``json`` are repository-relative.

    Raises:
        FileNotFoundError: If the bundle manifest has not been generated.
    """
    manifest_path = config.paths.manifest_bundles
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"no bundle manifest at {manifest_path}; run `doculens generate-bundles` first"
        )
    bundles = pd.read_csv(manifest_path)
    if split is not None:
        bundles = bundles[bundles["split"] == split]

    root = config.paths.root
    rows: list[dict[str, object]] = []
    for bundle in bundles.itertuples(index=False):
        directory = root / str(bundle.directory)
        for payload in sorted(directory.glob(f"{bundle.bundle_id}_d*.json")):
            doc_id = payload.stem
            image, text = directory / f"{doc_id}.png", directory / f"{doc_id}.txt"
            if not image.is_file() or not text.is_file():
                logger.warning("bundle document %s is missing its image or text", doc_id)
                continue
            record = json.loads(payload.read_text(encoding="utf-8"))
            rows.append(
                {
                    "doc_id": doc_id,
                    "doc_type": str(record.get("doc_type", "unknown")),
                    "split": str(bundle.split),
                    "degradation": str(bundle.degradation),
                    "level": int(bundle.level),
                    "image": str(image.relative_to(root)),
                    "txt": str(text.relative_to(root)),
                    "json": str(payload.relative_to(root)),
                    "bundle_id": str(bundle.bundle_id),
                }
            )
    if not rows:
        raise FileNotFoundError(
            f"no bundle documents found for split={split!r} under {config.paths.bundles_dir}"
        )
    frame = pd.DataFrame(rows)
    return frame.sort_values(["doc_id"]).reset_index(drop=True)
