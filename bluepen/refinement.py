"""Checklist verdicts and output handling for prompted self-refinement."""

import re
from typing import Dict, List, Optional, Tuple

SELF_REFINE_ATTEMPT_HISTORY_HEADER = (
    "### EARLIER ATTEMPTS THIS TURN (already rejected -- do not repeat them)\n"
)
MAX_ATTEMPT_HISTORY_CHARS = 400

VERDICT_ACCEPT = "ACCEPT"
VERDICT_REVISE = "REVISE"

_VERDICT_RE = re.compile(r"VERDICT\s*[:\-]?\s*\**\s*(ACCEPT|REVISE)\b", re.IGNORECASE)
# The v3 checklist: each rule is marked before any prose is written, and the
# verdict is then derived from the marks rather than composed freely.
_RULE_MARK_RE = re.compile(
    r"^\s*\**([RC])(\d+)\**\s*[:\-]\s*\**\s*(PASS|FAIL|COVERED|MISSING)\b",
    re.IGNORECASE | re.MULTILINE,
)
# Only strip lines that carry an actual mark. A critique legitimately starts
# "C1 - Ask about any physical limitations", and a looser pattern deleted it,
# leaving an empty critique that the loop then treated as a reason to give up.
_RULE_LINE_RE = re.compile(
    r"^\s*\**[RC]\d+\**\s*[:\-]\s*\**\s*(?:PASS|FAIL|COVERED|MISSING)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)
# A mark that means "this draft must change".
_FAILING_MARKS = {"FAIL", "MISSING"}
_FEEDBACK_RE = re.compile(r"FEEDBACK\s*[:\-]\s*", re.IGNORECASE)
# Prompt scaffolding the rewrite step sometimes echoes back. These are artifacts
# of asking for a labelled output, not content, so they are stripped. Anything
# that changes what the reply *says* is left alone: a lead-in before the stop
# token, a second question, or a recommendation must stay visible to the guard,
# otherwise the reply would look compliant because of post-processing rather than
# because the model refined itself.
_LABEL_RE = re.compile(
    r"^\s*(?:\*\*)?(?:rewritten\s+(?:reply|question)|revised\s+(?:reply|question)|"
    r"reply|question|answer|output|final)(?:\*\*)?\s*[:\-]\s*",
    re.IGNORECASE,
)


def parse_rule_marks(raw: str) -> Dict[str, str]:
    """Extract checklist marks: rule marks (R1: PASS/FAIL) from the question
    checker, or coverage marks (C1: COVERED/MISSING) from the stop checker."""
    return {
        f"{prefix.upper()}{number}": mark.upper()
        for prefix, number, mark in _RULE_MARK_RE.findall(raw or "")
    }


def parse_feedback(raw: str) -> Tuple[str, Optional[str]]:
    """Split a feedback reply into its text and its ACCEPT/REVISE indicator.

    The verdict is the paper's "stopping indicator ... extracted from the
    feedback". An absent or unparseable verdict returns None, which the caller
    treats as a reason to stop rather than to guess.

    When the reply carries a rule checklist, the verdict is DERIVED from the
    marks rather than read off the VERDICT line. The prompt promises exactly
    that ("the verdict is fixed by the marks"), and deriving it removes the
    failure mode where the reviewer passes every rule and then writes REVISE
    anyway.
    """
    text = (raw or "").strip()
    if not text:
        return "", None

    verdict: Optional[str] = None
    match = _VERDICT_RE.search(text)
    if match:
        verdict = match.group(1).upper()

    marks = parse_rule_marks(text)
    if marks:
        verdict = (
            VERDICT_REVISE
            if any(m in _FAILING_MARKS for m in marks.values())
            else VERDICT_ACCEPT
        )

    feedback = text
    label = _FEEDBACK_RE.search(text)
    if label:
        feedback = text[label.end() :]
    if match:
        # Drop the verdict line itself from the stored critique.
        verdict_start = feedback.upper().rfind("VERDICT")
        if verdict_start > 0:
            feedback = feedback[:verdict_start]
    feedback = _RULE_LINE_RE.sub("", feedback)
    feedback = feedback.strip().strip("*").strip()
    return feedback, verdict


def clean_refined_output(raw: str, stop_sentinel: str) -> str:
    """Remove output-format scaffolding from a rewrite, and nothing else."""
    text = (raw or "").strip()
    if not text:
        return ""

    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) > 1:
            text = parts[1]
            if text.lstrip().lower().startswith("json"):
                text = text.lstrip()[4:]
            text = text.strip()

    previous = None
    while previous != text:
        previous = text
        text = _LABEL_RE.sub("", text, count=1).strip()

    # A single pair of wrapping quotes around the whole reply.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'", "“", "’"}:
        inner = text[1:-1].strip()
        if inner and '"' not in inner:
            text = inner
    if len(text) >= 2 and text[0] == "“" and text[-1] == "”":
        text = text[1:-1].strip()

    sentinel = (stop_sentinel or "").strip()
    if sentinel and text.strip() == sentinel:
        return sentinel
    return text.strip()


def _render_attempt_history(attempts: List[Dict[str, str]]) -> str:
    """Previous (output, feedback) pairs, which the paper appends to the prompt
    so the model does not repeat a mistake it already made this turn."""
    if not attempts:
        return ""
    lines = [SELF_REFINE_ATTEMPT_HISTORY_HEADER]
    for index, attempt in enumerate(attempts, start=1):
        draft = str(attempt.get("draft") or "").strip()
        feedback = str(attempt.get("feedback") or "").strip()[
            :MAX_ATTEMPT_HISTORY_CHARS
        ]
        lines.append(f"Attempt {index}: {draft}")
        if feedback:
            lines.append(f"Reviewer said: {feedback}")
    return "\n".join(lines) + "\n\n"
