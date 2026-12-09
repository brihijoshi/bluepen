"""Fixed profile schemas and bounded updates for the profile baseline."""

import json
from typing import Any, Dict, Optional

PREFDISCO_CATEGORIES = (
    "background",
    "capability_and_constraints",
    "affective",
    "cognitive",
    "metacognitive",
)

# MediQ keeps the same structure -- five open attribute categories, the unknowns
# frontier, the same per-attribute fields and caps -- but the Ex Rec categories
# (affective/cognitive/metacognitive) describe a person deciding how to exercise,
# not a case being worked up. These are the standard history-taking headings, and
# like the Ex Rec ones they are domain-generic: they say where to look, never
# which option is right.
PREFDISCO_MEDIQ_CATEGORIES = (
    "presentation",
    "symptom_character",
    "history",
    "exposures_and_risks",
    "objective_findings",
)

# Amazon Books keeps the same structure and swaps the categories for the generic
# dimensions of reading taste. As with Ex Rec and MediQ the headings say where to
# look, never which book is right: this interviewer is candidate-blind, so naming
# anything closer to the label than "genres" or "pacing" would be a leak.
PREFDISCO_AMAZON_CATEGORIES = (
    "reading_identity",
    "content_preferences",
    "craft_preferences",
    "motivations",
    "dislikes_and_limits",
)


MAX_ATTRS_PER_CATEGORY = 6
MAX_UNKNOWNS = 5
MAX_CONTRADICTIONS = 3
MAX_VALUE_CHARS = 200
MAX_EVIDENCE_CHARS = 240


def default_prefdisco_profile(categories: Optional[tuple] = None) -> Dict[str, Any]:
    """
    Empty PrefDisco-style profile: every category open, nothing known yet.
    """
    categories = categories or PREFDISCO_CATEGORIES
    profile: Dict[str, Any] = {category: {} for category in categories}
    profile["unknowns"] = []
    profile["contradictions"] = []
    return profile


def _clip_unit(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return max(0.0, min(1.0, number))


def _short_text(value: Any, limit: int) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "unknown", "n/a"}:
        return None
    return text[:limit]


def _sanitize_prefdisco_attribute(entry: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        # Tolerate a bare value where the model skipped the object wrapper.
        value = _short_text(entry, MAX_VALUE_CHARS)
        if value is None:
            return None
        return {
            "value": value,
            "importance": None,
            "confidence": None,
            "evidence": None,
        }
    return {
        "value": _short_text(entry.get("value"), MAX_VALUE_CHARS),
        "importance": _clip_unit(entry.get("importance")),
        "confidence": _clip_unit(entry.get("confidence")),
        "evidence": _short_text(entry.get("evidence"), MAX_EVIDENCE_CHARS),
    }


def sanitize_prefdisco_profile(
    candidate: Any, categories: Optional[tuple] = None
) -> Optional[Dict[str, Any]]:
    """
    Coerce a model-produced profile into the fixed schema shape, or return None
    if it is unusable. Attribute *names* stay open; the structure does not.
    """
    if not isinstance(candidate, dict):
        return None

    categories = categories or PREFDISCO_CATEGORIES
    profile = default_prefdisco_profile(categories)

    for category in categories:
        raw_category = candidate.get(category)
        if not isinstance(raw_category, dict):
            continue
        attributes: Dict[str, Any] = {}
        for name, entry in raw_category.items():
            if len(attributes) >= MAX_ATTRS_PER_CATEGORY:
                break
            key = _short_text(name, 64)
            if not key:
                continue
            sanitized = _sanitize_prefdisco_attribute(entry)
            if sanitized is None:
                continue
            attributes[key] = sanitized
        profile[category] = attributes

    unknowns = []
    raw_unknowns = candidate.get("unknowns")
    if isinstance(raw_unknowns, list):
        for entry in raw_unknowns:
            if len(unknowns) >= MAX_UNKNOWNS:
                break
            if isinstance(entry, str):
                entry = {"attribute": entry}
            if not isinstance(entry, dict):
                continue
            attribute = _short_text(entry.get("attribute") or entry.get("name"), 64)
            if not attribute:
                continue
            unknowns.append(
                {
                    "attribute": attribute,
                    "category": _short_text(entry.get("category"), 64),
                    "importance": _clip_unit(entry.get("importance")),
                    "why_it_matters": _short_text(
                        entry.get("why_it_matters")
                        or entry.get("why")
                        or entry.get("reasoning"),
                        MAX_EVIDENCE_CHARS,
                    ),
                }
            )
    # Most decision-relevant first, so the agent prompt can just read the top.
    unknowns.sort(
        key=lambda item: (
            item.get("importance") is None,
            -(item.get("importance") or 0.0),
        )
    )
    profile["unknowns"] = unknowns

    contradictions = []
    raw_contradictions = candidate.get("contradictions")
    if isinstance(raw_contradictions, list):
        for entry in raw_contradictions:
            if len(contradictions) >= MAX_CONTRADICTIONS:
                break
            if isinstance(entry, str):
                entry = {"description": entry}
            if not isinstance(entry, dict):
                continue
            description = _short_text(
                entry.get("description") or entry.get("summary"), MAX_EVIDENCE_CHARS
            )
            if not description:
                continue
            contradictions.append(
                {
                    "description": description,
                    "evidence": _short_text(
                        entry.get("evidence") or entry.get("reasoning"),
                        MAX_EVIDENCE_CHARS,
                    ),
                }
            )
    profile["contradictions"] = contradictions

    return profile


def _parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    """
    Parse a JSON object out of a model reply, tolerating code fences and prose.
    """
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1] if len(text.split("```")) > 1 else text
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
