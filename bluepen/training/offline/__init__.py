"""Training-example selection for the offline BluePen comparisons."""

from __future__ import annotations

import json
import math
from pathlib import Path


def examples_for_group(group: dict, method: str):
    """Yield complete dialogues, preference pairs, or answered questions."""
    candidates = group["candidates"]
    if len(candidates) != 8:
        raise ValueError(f"{group['case_id']}: expected eight sampled conversations")
    for candidate in candidates:
        messages = candidate["messages"]
        if not messages or not any(m["role"] == "assistant" for m in messages):
            raise ValueError(f"{group['case_id']}: candidate has no policy response")
        if any(
            m["role"] not in {"system", "assistant", "user"}
            or not isinstance(m["content"], str)
            for m in messages
        ):
            raise ValueError(f"{group['case_id']}: malformed chat messages")

    if method == "sdpo":
        for candidate in candidates:
            messages = candidate["messages"]
            for i, (question, reply) in enumerate(zip(messages, messages[1:])):
                if question["role"] == "assistant" and reply["role"] == "user":
                    yield {"messages": messages, "question_index": i}
        return

    valid = []
    for candidate in candidates:
        if not isinstance(candidate["valid"], bool):
            raise ValueError("valid must be a JSON boolean")
        if candidate["valid"]:
            reward = candidate["reward"]
            if (
                not isinstance(reward, (int, float))
                or isinstance(reward, bool)
                or not math.isfinite(reward)
            ):
                raise ValueError("a valid candidate needs a finite shaped reward")
            valid.append(candidate)
    if not valid:
        return
    chosen = max(valid, key=lambda c: c["reward"])
    if method == "sft":
        yield {"messages": chosen["messages"]}
    elif method == "dpo":
        for rejected in sorted(valid, key=lambda c: c["reward"])[:3]:
            if rejected["reward"] < chosen["reward"]:
                yield {"chosen": chosen["messages"], "rejected": rejected["messages"]}
    else:
        raise ValueError(f"unknown offline method {method!r}")


def load_examples(path: Path, method: str) -> list[dict]:
    rows = []
    seen = set()
    dataset = None
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            group = json.loads(line)
            case_id = group["case_id"]
            if case_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate case {case_id!r}")
            seen.add(case_id)
            if dataset is not None and group["dataset"] != dataset:
                raise ValueError(f"{path}:{line_number}: train on one dataset per run")
            dataset = group["dataset"]
            rows.extend(examples_for_group(group, method))
    if not rows:
        raise ValueError(f"{path}: no {method} training examples")
    return rows
