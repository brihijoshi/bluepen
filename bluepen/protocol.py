"""Shared interviewer policy and conversation lifecycle."""

import json
from importlib.resources import files

from . import profile as profiles
from .refinement import (
    _render_attempt_history,
    clean_refined_output,
    parse_feedback,
    VERDICT_REVISE,
)
from .user_sim import public_task, respond, transcript

STOP = "[END_OF_CONVERSATION]"
PROMPTS = json.loads(files("bluepen").joinpath("interviewer_prompts.json").read_text())
CATEGORIES = {
    "exercisepred": profiles.PREFDISCO_CATEGORIES,
    "mediq": profiles.PREFDISCO_MEDIQ_CATEGORIES,
    "bookrec": profiles.PREFDISCO_AMAZON_CATEGORIES,
}


def _messages(template, fields):
    return [
        {"role": "system", "content": template["system"]},
        {"role": "user", "content": template["user"].format(**fields)},
    ]


def _refine(policy, templates, draft, fields, iterations):
    attempts = []
    for _ in range(iterations):
        prefix = "stop_" if draft == STOP else ""
        fields = dict(
            fields, draft=draft, attempt_history_block=_render_attempt_history(attempts)
        )
        critique = policy(
            _messages(templates[prefix + "feedback"], fields), max_tokens=320
        )
        feedback, verdict = parse_feedback(critique)
        if verdict != VERDICT_REVISE or not feedback:
            break
        fields["feedback"] = feedback
        rewrite = policy(
            _messages(templates[prefix + "rewrite"], fields), max_tokens=128
        )
        revision = clean_refined_output(rewrite, STOP)
        if not revision:
            break
        attempts.append({"draft": draft, "feedback": feedback})
        draft = revision
    return draft


def interview(
    case,
    policy,
    simulator,
    *,
    method="prompted",
    max_turns=20,
    temperature=0.7,
    refine_iterations=5,
):
    """Run one interview. The evaluator receives only the spoken history."""
    if method not in {"prompted", "profile", "self-refine"}:
        raise ValueError(f"Unknown interview method: {method}")
    if max_turns < 1 or refine_iterations < 1:
        raise ValueError("Turn and refinement budgets must be positive")
    dataset = case["dataset"]
    templates = PROMPTS[dataset]
    categories = CATEGORIES[dataset]
    profile = profiles.default_prefdisco_profile(categories)
    fields = {
        "task_aware_block": public_task(case),
        "stop_sentinel": STOP,
        "conversation_history": "Empty conversation history. Start a new conversation with the user.",
        "structured_profile_json": json.dumps(profile),
    }
    template = templates["profile" if method == "profile" else "prompted"]
    initial = _messages(template, fields)
    history = []
    terminal = []
    termination = "limit"
    for _ in range(max_turns):
        prefix = _messages(template, fields) if method == "profile" else initial
        messages = prefix + history
        question = policy(messages, temperature=temperature, max_tokens=128).strip()
        if method == "self-refine":
            question = _refine(policy, templates, question, fields, refine_iterations)
        turn = {"role": "assistant", "content": question}
        if not question or STOP in question:
            termination = "stop" if question == STOP else "invalid_stop"
            terminal = [turn]
            break
        history.append(turn)
        reply = respond(case, history, simulator)
        history.append({"role": "user", "content": reply})
        if method != "prompted":
            fields["conversation_history"] = transcript(history)
        if method == "profile":
            fields["current_profile"] = json.dumps(profile, indent=2)
            updated = policy(_messages(templates["extract"], fields), max_tokens=1024)
            parsed = profiles._parse_json_object(updated)
            profile = profiles.sanitize_prefdisco_profile(parsed, categories) or profile
            fields["structured_profile_json"] = json.dumps(profile, indent=2)
    return {
        "history": history,
        "messages": initial + history + terminal,
        "turns": len(history) // 2,
        "termination": termination,
    }


def shaped_reward(raw, turns, termination):
    if termination == "invalid_stop":
        return 0.0
    penalty = min(0.16, 0.02 * max(turns - 12, 0))
    if termination == "limit":
        penalty += 0.20
    return max(-1.0, min(1.0, raw - penalty))
