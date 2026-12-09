"""Grounded user simulation with matched behavior controls across policies."""

from functools import lru_cache
from importlib.resources import files
import json
import re

from . import controls
from .mcq_options import build_mcq_option_presentation


@lru_cache(maxsize=1)
def _prompts():
    return json.loads(
        files(__package__).joinpath("prompts.json").read_text(encoding="utf-8")
    )


def transcript(history):
    return "\n".join(
        f"{item['role'].capitalize()}: {item['content']}" for item in history
    )


def option_presentation(case, role):
    return build_mcq_option_presentation(
        options=case["options"],
        answer_idx=case.get("answer_idx"),
        answer=case.get("answer"),
        option_shuffle_seed=case.get("option_shuffle_seed", 1234),
        example_id=str(case["id"]),
        robustness_run_idx=case.get("robustness_run_idx", 0),
        role=role,
    )


def public_task(case):
    """Build the policy-visible task description from an explicit field allowlist."""
    if case["dataset"] in {"exercisepred", "bookrec"}:
        return ""
    if case["dataset"] != "mediq":
        raise ValueError(f"Unsupported dataset: {case['dataset']!r}")
    options = option_presentation(case, "interviewer").presented_options
    return (
        "### TASK TARGET (FOR THIS CASE)\nA separate downstream evaluator will answer this "
        "multiple-choice question. Use it only to decide what case information to ask the nurse for:\n"
        + case["question"]
        + "\n\nOptions:\n"
        + "\n".join(f"- {key}: {value}" for key, value in options.items())
        + "\n\n"
    )


def respond(case, history, model):
    """Return only the spoken reply after validating its disclosure and grounding metadata."""
    if not history or history[-1]["role"] != "assistant":
        raise ValueError("A simulator response requires an interviewer question.")
    context = case["context"]
    if not isinstance(context, str) or not context.strip():
        raise ValueError("A simulator case requires nonempty text in context.")
    seeds = dict(
        generation_seed=case.get("seed", 1234),
        robustness_run_idx=case.get("robustness_run_idx", 0),
        user_id=str(case["id"]),
    )
    levels = {}
    for key in (
        "length_constraint",
        "sim_willingness_to_share",
        "sim_willingness_to_read",
    ):
        value = case.get(key, -1)
        if type(value) is not int or value not in range(-1, 4):
            raise ValueError(f"{key} must be -1 or a level between 0 and 3")
        levels[key] = controls.resolve_sim_control(value, control_name=key, **seeds)
    length = levels["length_constraint"]
    share = levels["sim_willingness_to_share"]
    read = levels["sim_willingness_to_read"]
    selector = controls.resolve_clause_selector(**seeds)
    prompts = _prompts()[case["dataset"]]
    instruction = prompts["user"].format(
        user_history=context,
        conversation_history=transcript(history),
        clause_selector=selector,
        length_descriptor=controls._budgeted_length_descriptor(length),
        willingness_to_read_descriptor=controls._budgeted_willingness_to_read_descriptor(
            read
        ),
        willingness_to_share_descriptor=controls._budgeted_willingness_to_share_descriptor(
            share
        ),
    )
    messages = [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": instruction},
    ]
    token_limit = 768 + max(64, 3 * controls.BUDGETED_RESPONSE_WORD_LIMITS[length])
    for attempt in range(3):
        raw = model(messages, temperature=0.0, max_tokens=token_limit)
        responses = re.split(r"(?im)^\s*Response:\s*", raw)
        reply = responses[-1].strip()
        errors = controls.validate_budgeted_response(
            raw_response=raw,
            cleaned_response=reply,
            length_level=length,
            share_level=share,
            read_level=read,
            clause_selector=selector,
            grounding_context=context,
            request_context=history[-1]["content"],
        )
        if len(responses) != 2 or not reply:
            errors.append("Include one nonempty final Response line.")
        if not errors:
            return reply
        if attempt < 2:
            messages = messages[:2] + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": "Correct the response contract. " + " ".join(errors),
                },
            ]
    raise ValueError(
        "Simulator response failed its grounded controls: " + " ".join(errors)
    )
