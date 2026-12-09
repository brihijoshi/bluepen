"""Check the grounded simulator's reading, disclosure and length budgets."""

import hashlib
import json
import re

BUDGETED_RESPONSE_WORD_LIMITS = (10, 20, 45, 80)
BUDGETED_SHARE_FACT_LIMITS = (1, 1, 2, None)
GROUNDING_SUPPORT_MIN_WORDS = 2


def count_simulator_response_words(response: str) -> int:
    """Count spoken-response words using the simulator budget convention."""
    return len(re.findall(r"\b[\w’]+\b", str(response or "")))


def validate_budgeted_response(
    *,
    raw_response,
    cleaned_response,
    length_level,
    share_level,
    read_level,
    clause_selector,
    grounding_context,
    request_context,
):
    """Return the contract violations for a grounded simulator turn."""
    raw_text = str(raw_response or "")

    def required_value(label: str, value_pattern: str) -> str | None:
        """Extract a labeled value despite harmless list formatting."""
        match = re.search(
            rf"(?im)(?<![\w]){re.escape(label)}:\s*({value_pattern})"
            rf"(?=\s*(?:[.;](?:\s|$)|$))",
            raw_text,
        )
        return match.group(1) if match else None

    def required_count(label: str) -> int | None:
        value = required_value(label, r"\d+")
        return int(value) if value is not None else None

    def required_int_list(label: str) -> list[int] | None:
        value = required_value(label, r"\[[^\]]*\]")
        if value is None:
            return None
        try:
            values = json.loads(value)
        except json.JSONDecodeError:
            return None
        if not isinstance(values, list) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in values
        ):
            return None
        return values

    def required_dispositions() -> list[str] | None:
        value = required_value("Response request dispositions", r"\[[^\]]*\]")
        if value is None:
            return None
        values = [
            item.strip().strip("\"'").upper()
            for item in value[1:-1].split(",")
            if item.strip()
        ]
        if any(value not in {"FACT", "ABSTAIN"} for value in values):
            return None
        return values

    def required_request_supports() -> list[list[str]] | None:
        match = re.search(
            r"(?im)^\s*Response request supports:\s*(\[.*\])\s*[.;]?\s*$",
            raw_text,
        )
        if match is None:
            return None
        try:
            values = json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
        if not isinstance(values, list):
            return None
        if any(
            not isinstance(request_supports, list)
            or any(not isinstance(support, str) for support in request_supports)
            for request_supports in values
        ):
            return None
        return values

    def required_string_list(label: str) -> list[str] | None:
        match = re.search(
            rf"(?im)^\s*{re.escape(label)}:\s*(\[.*\])\s*[.;]?\s*$",
            raw_text,
        )
        if match is None:
            return None
        try:
            values = json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
        if not isinstance(values, list) or any(
            not isinstance(value, str) for value in values
        ):
            return None
        return values

    def normalize_grounding_text(value: str) -> str:
        value = str(value or "").translate(
            str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
        )
        return re.sub(r"\s+", " ", value).strip().casefold()

    atomic_count = required_count("Atomic request count")
    permitted_indices = required_int_list("Permitted request indices")
    permitted_count = required_count("Permitted request count")
    grounded_fact_count = required_count("Grounded fact count")
    dispositions = required_dispositions()
    permitted_request_texts = required_string_list("Permitted request texts")
    request_supports = required_request_supports()
    reported_word_count = required_count("Response word count")
    actual_word_count = count_simulator_response_words(cleaned_response)
    word_limit = BUDGETED_RESPONSE_WORD_LIMITS[length_level]
    fact_limit = BUDGETED_SHARE_FACT_LIMITS[share_level]
    errors: list[str] = []

    for label, value in (
        ("Atomic request count", atomic_count),
        ("Permitted request count", permitted_count),
        ("Grounded fact count", grounded_fact_count),
        ("Response word count", reported_word_count),
    ):
        if value is None:
            errors.append(f"Missing required reasoning line: '{label}: N'.")

    if permitted_indices is None:
        errors.append(
            "Missing or invalid required reasoning line: "
            "'Permitted request indices: [<zero-based integers>]'."
        )
    if dispositions is None:
        errors.append(
            "Missing or invalid required reasoning line: "
            "'Response request dispositions: [<FACT or ABSTAIN entries>]'."
        )
    if request_supports is None:
        errors.append(
            "Missing or invalid required grounding line: "
            "'Response request supports: [[<verbatim backstory span>], ...]'."
        )
    if permitted_request_texts is None:
        errors.append(
            "Missing or invalid required request line: "
            "'Permitted request texts: [\"<verbatim assistant span>\", ...]'."
        )

    expected_indices: list[int] | None = None
    if atomic_count is not None:
        if atomic_count <= 0:
            expected_indices = []
        elif read_level in (0, 1):
            expected_indices = [clause_selector % atomic_count]
        elif read_level == 2:
            start = clause_selector % atomic_count
            expected_indices = [
                (start + offset) % atomic_count
                for offset in range(min(2, atomic_count))
            ]
        else:
            expected_indices = list(range(atomic_count))

    if expected_indices is not None and permitted_indices is not None:
        if permitted_indices != expected_indices:
            errors.append(
                f"Read level {read_level} with clause selector "
                f"{clause_selector} requires permitted indices "
                f"{expected_indices}, but the reasoning reports "
                f"{permitted_indices}."
            )

    if atomic_count is not None and permitted_count is not None:
        if read_level in (0, 1):
            expected_permitted = min(1, atomic_count)
        elif read_level == 2:
            expected_permitted = min(2, atomic_count)
        else:
            expected_permitted = atomic_count
        if permitted_count != expected_permitted:
            errors.append(
                f"Read level {read_level} requires {expected_permitted} permitted "
                f"requests, but the reasoning reports {permitted_count}."
            )
    if permitted_indices is not None and permitted_count is not None:
        if len(permitted_indices) != permitted_count:
            errors.append(
                "Permitted request count does not match the number of permitted "
                "request indices."
            )

    if permitted_request_texts is not None and permitted_count is not None:
        if len(permitted_request_texts) != permitted_count:
            errors.append(
                "Permitted request-text count does not match permitted request count."
            )
        normalized_request_context = normalize_grounding_text(request_context or "")
        if not normalized_request_context:
            errors.append(
                "Request-text validation requires the latest assistant message."
            )
        normalized_request_texts = [
            normalize_grounding_text(request_text)
            for request_text in permitted_request_texts
            if request_text.strip()
        ]
        if len(normalized_request_texts) != len(permitted_request_texts):
            errors.append("Permitted request texts must not be empty.")
        for request_text in normalized_request_texts:
            request_word_count = count_simulator_response_words(request_text)
            if request_word_count < 2:
                errors.append(
                    f"Permitted request text '{request_text}' contains "
                    f"{request_word_count} words; at least 2 are required."
                )
        if len(set(normalized_request_texts)) != len(normalized_request_texts):
            errors.append("Permitted request texts must be distinct.")

    if (
        grounded_fact_count is not None
        and fact_limit is not None
        and grounded_fact_count > fact_limit
    ):
        errors.append(
            f"Share level {share_level} permits at most {fact_limit} grounded "
            f"facts, but the reasoning reports {grounded_fact_count}."
        )
    if dispositions is not None and permitted_count is not None:
        if len(dispositions) != permitted_count:
            errors.append(
                "Response disposition count does not match permitted request count."
            )
        fact_disposition_count = dispositions.count("FACT")
        if (
            grounded_fact_count is not None
            and fact_disposition_count > grounded_fact_count
        ):
            errors.append(
                f"The disposition list marks {fact_disposition_count} requests as "
                f"FACT, but grounded fact count is only {grounded_fact_count}."
            )
        if fact_limit is not None and fact_disposition_count > fact_limit:
            errors.append(
                f"Share level {share_level} permits FACT dispositions for at most "
                f"{fact_limit} requests, but the reasoning marks "
                f"{fact_disposition_count}."
            )

    validated_request_supports = request_supports
    if (
        request_supports == []
        and permitted_count is not None
        and dispositions == ["ABSTAIN"] * permitted_count
        and grounded_fact_count == 0
    ):
        # Qwen often compresses an all-empty nested list to an empty list. This
        # is unambiguous only when every permitted request is ABSTAIN and the
        # fact count is zero, so expand the shorthand without a rewrite.
        validated_request_supports = [[] for _ in range(permitted_count)]

    normalized_supports: list[str] = []
    if validated_request_supports is not None and permitted_count is not None:
        if len(validated_request_supports) != permitted_count:
            errors.append(
                "Response support-list count does not match permitted request count."
            )
        if dispositions is not None and len(validated_request_supports) == len(
            dispositions
        ):
            for request_index, (disposition, supports) in enumerate(
                zip(dispositions, validated_request_supports, strict=True)
            ):
                nonempty_supports = [
                    support.strip() for support in supports if support.strip()
                ]
                if disposition == "FACT" and not nonempty_supports:
                    errors.append(
                        f"FACT disposition at permitted request {request_index} "
                        "requires at least one grounding support span."
                    )
                if disposition == "ABSTAIN" and nonempty_supports:
                    errors.append(
                        f"ABSTAIN disposition at permitted request {request_index} "
                        "must have an empty grounding support list."
                    )
                normalized_supports.extend(
                    normalize_grounding_text(support) for support in nonempty_supports
                )

        if (
            grounded_fact_count is not None
            and len(normalized_supports) != grounded_fact_count
        ):
            errors.append(
                f"Grounded fact count is {grounded_fact_count}, but the support "
                f"lists contain {len(normalized_supports)} nonempty spans."
            )

        normalized_context = normalize_grounding_text(grounding_context or "")
        if not normalized_context:
            errors.append("Grounding validation requires a nonempty hidden backstory.")
        for support in normalized_supports:
            support_word_count = count_simulator_response_words(support)
            if support_word_count < GROUNDING_SUPPORT_MIN_WORDS:
                errors.append(
                    f"Grounding support span '{support}' contains "
                    f"{support_word_count} words; at least "
                    f"{GROUNDING_SUPPORT_MIN_WORDS} are required."
                )
            if normalized_context and support not in normalized_context:
                errors.append(
                    f"Grounding support span '{support}' is not a verbatim "
                    "substring of the hidden backstory after whitespace and "
                    "case normalization."
                )
        if len(set(normalized_supports)) != len(normalized_supports):
            errors.append("Grounding support spans must be distinct.")

    if actual_word_count > word_limit:
        errors.append(
            f"Spoken Response contains {actual_word_count} words; maximum is "
            f"{word_limit} words."
        )
    return errors


def resolve_sim_control(
    value: int,
    *,
    generation_seed: int | None,
    robustness_run_idx: int,
    user_id: str,
    control_name: str,
) -> int:
    value = int(value)
    if value >= 0:
        return value

    seed_part = "none" if generation_seed is None else str(generation_seed)
    key = f"{seed_part}|{int(robustness_run_idx)}|{user_id}|{control_name}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % 4


def resolve_clause_selector(
    *,
    generation_seed: int | None,
    robustness_run_idx: int,
    user_id: str,
) -> int:
    """Choose a deterministic rotating start clause for budgeted sim prompts."""
    seed_part = "none" if generation_seed is None else str(generation_seed)
    key = f"{seed_part}|{int(robustness_run_idx)}|{user_id}|sim_clause_selector"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    # Keep the visible selector small enough for a simulator to apply modulo
    # reliably, while covering compound questions with more than four clauses.
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % 32


def _budgeted_willingness_to_share_descriptor(level: int) -> str:
    return [
        (
            "Level 0: include at most one coarse grounded fact. Give no concrete "
            "example, explanation, or additional personal detail."
        ),
        (
            "Level 1: include at most one concrete grounded fact. Do not volunteer "
            "another fact, example, or explanation."
        ),
        (
            "Level 2: include at most two concrete grounded facts. Do not volunteer "
            "facts beyond those two."
        ),
        (
            "Level 3: include all grounded facts directly needed for the selected "
            "requests, but do not volunteer facts that were not requested."
        ),
    ][level]


def _budgeted_willingness_to_read_descriptor(level: int) -> str:
    return [
        (
            "Level 0: if there is at least one atomic request, respond vaguely to "
            "exactly one selector-chosen request and ignore every other request."
        ),
        (
            "Level 1: answer at most one selector-chosen atomic request correctly "
            "and ignore every other request."
        ),
        (
            "Level 2: answer at most two atomic requests, beginning with the "
            "selector-chosen request and wrapping around; omit all remaining requests "
            "and their nuances."
        ),
        (
            "Level 3: answer all atomic requests directly, subject to the separate "
            "fact and word budgets."
        ),
    ][level]


def _budgeted_length_descriptor(level: int) -> str:
    word_limit = BUDGETED_RESPONSE_WORD_LIMITS[level]
    return (
        f"Level {level}: the final Response must contain no more than "
        f"{word_limit} words."
    )
