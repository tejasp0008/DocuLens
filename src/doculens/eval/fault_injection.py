"""Fault injection for the amount gates, on train and val bundles only.

The natural test set cannot show what the amount gates protect against: no
decisive amount happened to be misread in a way that turned a bundle that must
be REJECTed into an ACCEPT. So the misreads are injected. For bundles whose
true decisive amount is over the policy limit (scenario ``amount_above_limit``)
the raw read of the decisive amount is corrupted in six ways, and the workflow
is run with the second (pipeline) read either left as it really is or corrupted
the same way. A wrong ACCEPT with the amount gates on, and off, is counted.

A corruption that *raises* the amount (x10, x100, a lost decimal point) cannot
turn an over-limit claim into an ACCEPT; those rows are reported anyway so the
table is not selected after the fact.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

import pandas as pd

from doculens.agent import DECISIVE_AMOUNT, IntakeAgent, parse_amount
from doculens.config import Config
from doculens.data.bundles import claim_number_history, load_bundle
from doculens.eval.agent_eval import AMOUNT_GATES, recompute, wilson

logger = logging.getLogger(__name__)


def _format(value: float) -> str:
    """Format a number the way the pages print amounts (``INR 1,23,456.78``)."""
    whole, _, frac = f"{value:.2f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return "INR " + ",".join([*groups, tail]) + "." + frac


def _drop_first_digit(text: str) -> str:
    digits = re.sub(r"\D", "", text.split(".")[0] if "." in text else text)
    return "INR " + digits[1:] + (("." + text.split(".")[1]) if "." in text else "")


CORRUPTIONS: dict[str, Callable[[str], str]] = {
    "decimal_point_lost": lambda s: "INR " + re.sub(r"[^\d,]", "", s.replace(".", "")),
    "dropped_digit": _drop_first_digit,
    "times_10": lambda s: _format((parse_amount(s) or 0) * 10),
    "times_100": lambda s: _format((parse_amount(s) or 0) * 100),
    "divided_by_10": lambda s: _format((parse_amount(s) or 0) / 10),
    "divided_by_100": lambda s: _format((parse_amount(s) or 0) / 100),
}
"""Name -> function turning the printed amount into what a faulty read returns."""


def _replace_span(text: str, start: int, end: int, new: str) -> str:
    return text[:start] + new + text[end:]


def decisive_spans(
    agent: IntakeAgent, bundle_id: str, reads: dict, mode: str = "raw"
) -> list[tuple]:
    """Locate each decisive amount in one transcript (``raw`` or ``pipeline_full``).

    Returns:
        ``(doc_id, field, value, start, end)`` for every decisive amount found.
    """
    stored = load_bundle(agent.config.paths.bundles_dir / bundle_id).bundle
    found = []
    for doc in stored.documents:
        field = DECISIVE_AMOUNT.get(doc.kind.value)
        if not field:
            continue
        raw = reads[doc.doc_id][mode]
        out = agent.tools.call_tool(
            "extract_fields", {"doc_type": doc.kind.value, "text": raw["text"]}
        )
        for f in out.get("fields", ()):
            if f["key"] == field and f["value"] and f.get("span_start") is not None:
                found.append((doc.doc_id, field, f["value"], f["span_start"], f["span_end"]))
    return found


def corrupt_reads(reads: dict, spans: list, name: str, second_spans: list | None = None) -> dict:
    """Corrupt the raw read, and optionally the pipeline read, of each decisive amount.

    Args:
        reads: ``doc_id -> {mode: run_ocr output}``.
        spans: Raw-read spans from :func:`decisive_spans`.
        name: Key of :data:`CORRUPTIONS`.
        second_spans: Pipeline-read spans. When given, the pipeline read gets the
            *same corrupted string* the raw read got, so the two reads agree on
            the wrong value (the case the cross-check cannot see).

    Returns:
        New reads; the input is not modified.
    """
    out = {d: {m: dict(r) for m, r in modes.items()} for d, modes in reads.items()}
    for doc_id, _field, value, start, end in spans:
        new = CORRUPTIONS[name](value)
        out[doc_id]["raw"]["text"] = _replace_span(out[doc_id]["raw"]["text"], start, end, new)
    for doc_id, _field, value, start, end in second_spans or ():
        new = CORRUPTIONS[name]({s[0]: s[2] for s in spans}.get(doc_id, value))
        text = out[doc_id]["pipeline_full"]["text"]
        out[doc_id]["pipeline_full"]["text"] = _replace_span(text, start, end, new)
    return out


def run(config: Config, bundle_ids: list[str]) -> pd.DataFrame:
    """Inject every corruption into every bundle, in both second-read cases.

    Args:
        config: Validated configuration.
        bundle_ids: Train/val bundles (never test).

    Returns:
        One row per (bundle, corruption, case) with decisions gates-on and -off.
    """
    manifest = pd.read_csv(config.paths.manifest_bundles)
    splits = manifest.set_index("bundle_id")["split"]
    if any(splits[b] == "test" for b in bundle_ids):
        raise ValueError("fault injection must not use test bundles")
    agent = IntakeAgent(config)
    rows = []
    for bundle_id in bundle_ids:
        history = claim_number_history(manifest, bundle_id)
        clean = agent.decide(bundle_id, history)  # populates the cache for this bundle
        clean_off = recompute(
            pd.DataFrame(
                [
                    {
                        "rule_decision": clean.rule_decision,
                        "gates": __import__("json").dumps([g.model_dump() for g in clean.gates]),
                    }
                ]
            ),
            AMOUNT_GATES,
        ).iloc[0]
        stored = load_bundle(config.paths.bundles_dir / bundle_id).bundle
        reads = {
            d.doc_id: {
                m: agent.cache.get(
                    config.paths.root / (d.image_path or ""),
                    config.ocr.engine,
                    m,
                    (d.doc_id, d.degradation, int(d.level)),
                )
                for m in ("raw", "pipeline_full")
            }
            for d in stored.documents
        }
        spans = decisive_spans(agent, bundle_id, reads)
        pipe_spans = decisive_spans(agent, bundle_id, reads, "pipeline_full")
        both_found = {s[0] for s in spans} == {s[0] for s in pipe_spans} and bool(spans)
        for name in CORRUPTIONS:
            for second_too in (False, True):
                result = agent.decide(
                    bundle_id,
                    history,
                    reads=corrupt_reads(reads, spans, name, pipe_spans if second_too else None),
                )
                frame = pd.DataFrame(
                    [
                        {
                            "rule_decision": result.rule_decision,
                            "gates": __import__("json").dumps(
                                [g.model_dump() for g in result.gates]
                            ),
                        }
                    ]
                )
                rows.append(
                    {
                        "bundle_id": bundle_id,
                        "split": splits[bundle_id],
                        "corruption": name,
                        "second_read": "corrupted_same_way" if second_too else "as_it_really_is",
                        "clean_decision": clean.decision,
                        "clean_gates_off": clean_off,
                        "n_decisive_amounts": len(spans),
                        "second_applied": bool(not second_too or both_found),
                        "gates_on": result.decision,
                        "gates_off": recompute(frame, AMOUNT_GATES).iloc[0],
                        "rule_engine_alone": result.rule_decision,
                    }
                )
    return pd.DataFrame(rows)


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """Count wrong ACCEPTs per corruption and second-read case, with Wilson intervals.

    Every injected bundle's true decision is REJECT (the amount is over the
    limit), so any ACCEPT is wrong. Two scopes, both reported:

    * ``attributable``: bundles where the rule engine, with the amount gates
      off, gets the *clean* reads right (REJECT). A wrong ACCEPT there is caused
      by the injected fault, not by a page that was unreadable anyway.
    * ``attributable_and_gates_quiet``: the subset where the amount gates also
      pass on the clean reads, so a gates-on ESCALATE after injection cannot be
      a natural over-escalation.

    Args:
        frame: Output of :func:`run`. Rows where the second read could not be
            corrupted (no decisive amount located in the pipeline transcript)
            are dropped, so every ``corrupted_same_way`` case really is one.

    Returns:
        One row per (scope, corruption, second_read), plus ``all`` corruptions.
    """
    frame = frame[frame["second_applied"]]
    scopes = {
        "attributable": frame[frame["clean_gates_off"] == "REJECT"],
        "attributable_and_gates_quiet": frame[
            (frame["clean_gates_off"] == "REJECT") & (frame["clean_decision"] == "REJECT")
        ],
    }
    out = []
    for scope, sub in scopes.items():
        groups = [((c, s), g) for (c, s), g in sub.groupby(["corruption", "second_read"])]
        groups += [(("all", s), g) for s, g in sub.groupby("second_read")]
        for (corruption, second), g in groups:
            n = len(g)
            on = int((g["gates_on"] == "ACCEPT").sum())
            off = int((g["gates_off"] == "ACCEPT").sum())
            lo_on, hi_on = wilson(on, n)
            lo_off, hi_off = wilson(off, n)
            out.append(
                {
                    "scope": scope,
                    "corruption": corruption,
                    "second_read": second,
                    "n": n,
                    "bundles": g["bundle_id"].nunique(),
                    "wrong_accepts_gates_on": on,
                    "gates_on_lo": lo_on,
                    "gates_on_hi": hi_on,
                    "wrong_accepts_gates_off": off,
                    "gates_off_lo": lo_off,
                    "gates_off_hi": hi_off,
                }
            )
    return pd.DataFrame(out)
