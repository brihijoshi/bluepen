from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import random
from typing import Any


def _presentation_label(index: int) -> str:
    """Return spreadsheet-style labels: A..Z, AA..AZ, and so on."""
    if index < 0:
        raise ValueError("Option label index must be non-negative.")
    value = index + 1
    pieces: list[str] = []
    while value:
        value, remainder = divmod(value - 1, 26)
        pieces.append(chr(ord("A") + remainder))
    return "".join(reversed(pieces))


def normalize_mcq_options(options: Any) -> dict[str, str]:
    """Normalize an option mapping without assuming a four-option task."""
    if isinstance(options, dict):
        normalized: dict[str, str] = {}
        for raw_key, raw_value in options.items():
            key = str(raw_key).strip().upper()
            if not key:
                raise ValueError("MCQ option labels must be non-empty.")
            if key in normalized:
                raise ValueError(f"Duplicate normalized MCQ option label: {key}")
            normalized[key] = str(raw_value).strip()
        return normalized

    if isinstance(options, list):
        return {
            _presentation_label(index): str(
                (
                    option.get("text")
                    or option.get("option")
                    or option.get("value")
                    or option
                )
                if isinstance(option, dict)
                else option
            ).strip()
            for index, option in enumerate(options)
        }

    return {}


def resolve_gold_option(
    *,
    answer_idx: Any,
    answer: Any,
    options: dict[str, str],
) -> str | None:
    """Resolve a source gold label from a label, numeric index, or answer text."""
    if not options:
        return None

    ordered_labels = list(options)
    raw_gold = str(answer_idx).strip().upper() if answer_idx is not None else ""
    if raw_gold in options:
        return raw_gold
    if raw_gold.isdigit():
        index = int(raw_gold)
        if 0 <= index < len(ordered_labels):
            return ordered_labels[index]
        if 1 <= index <= len(ordered_labels):
            return ordered_labels[index - 1]

    answer_text = str(answer).strip().casefold() if answer is not None else ""
    if answer_text:
        for label, option_text in options.items():
            if option_text.strip().casefold() == answer_text:
                return label
    return None


def _derived_shuffle_seed(
    *,
    option_shuffle_seed: int,
    example_id: str,
    robustness_run_idx: int,
    role: str,
) -> int:
    material = (
        f"{int(option_shuffle_seed)}|{example_id}|{int(robustness_run_idx)}|{role}"
    )
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


@dataclass(frozen=True)
class MCQOptionPresentation:
    source_options: dict[str, str]
    presented_options: dict[str, str]
    presented_to_source: dict[str, str]
    source_to_presented: dict[str, str]
    gold_source_label: str | None
    gold_presented_label: str | None
    option_shuffle_seed: int
    derived_shuffle_seed: int
    example_id: str
    robustness_run_idx: int
    role: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_mcq_option_presentation(
    *,
    options: Any,
    answer_idx: Any = None,
    answer: Any = None,
    option_shuffle_seed: int,
    example_id: str,
    robustness_run_idx: int,
    role: str,
) -> MCQOptionPresentation:
    """Build one reproducible, role-separated MCQ option presentation."""
    source_options = normalize_mcq_options(options)
    if not source_options:
        raise ValueError("MCQ inference requires at least one option.")

    gold_source_label = resolve_gold_option(
        answer_idx=answer_idx,
        answer=answer,
        options=source_options,
    )
    derived_seed = _derived_shuffle_seed(
        option_shuffle_seed=option_shuffle_seed,
        example_id=str(example_id),
        robustness_run_idx=robustness_run_idx,
        role=str(role),
    )

    shuffled_source_labels = list(source_options)
    random.Random(derived_seed).shuffle(shuffled_source_labels)
    presentation_labels = [
        _presentation_label(index) for index in range(len(shuffled_source_labels))
    ]
    presented_to_source = dict(
        zip(presentation_labels, shuffled_source_labels, strict=True)
    )
    source_to_presented = {
        source_label: presented_label
        for presented_label, source_label in presented_to_source.items()
    }
    presented_options = {
        presented_label: source_options[source_label]
        for presented_label, source_label in presented_to_source.items()
    }
    gold_presented_label = (
        source_to_presented.get(gold_source_label)
        if gold_source_label is not None
        else None
    )

    return MCQOptionPresentation(
        source_options=source_options,
        presented_options=presented_options,
        presented_to_source=presented_to_source,
        source_to_presented=source_to_presented,
        gold_source_label=gold_source_label,
        gold_presented_label=gold_presented_label,
        option_shuffle_seed=int(option_shuffle_seed),
        derived_shuffle_seed=derived_seed,
        example_id=str(example_id),
        robustness_run_idx=int(robustness_run_idx),
        role=str(role),
    )
