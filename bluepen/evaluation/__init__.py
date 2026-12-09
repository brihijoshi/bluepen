"""Downstream task metrics for a completed interview or privileged-context oracle."""

from functools import lru_cache
from importlib.resources import files
import json
from statistics import mean

from bluepen.user_sim import option_presentation, transcript


@lru_cache(maxsize=1)
def _prompts():
    return json.loads(
        files(__package__).joinpath("prompts.json").read_text(encoding="utf-8")
    )


def _messages(dataset, oracle, **fields):
    prompt = _prompts()[dataset + ("_oracle" if oracle else "")]
    return [
        {"role": role, "content": prompt[role].format(**fields)}
        for role in ("system", "user")
    ]


def _validated_output(model, messages, parser):
    """Retry malformed evaluator output before raising a scoring error."""
    for attempt in range(3):
        raw = model(messages, temperature=0.0, max_tokens=256)
        try:
            return parser(json.loads(raw))
        except ValueError as error:
            if attempt == 2:
                raise ValueError(
                    f"Invalid evaluator output after three attempts: {error}"
                ) from error


def _probabilities(result, labels):
    if not isinstance(result, dict) or set(result) != {"probabilities"}:
        raise ValueError("Expected a JSON object containing probabilities.")
    probs = result["probabilities"]
    if not isinstance(probs, dict) or set(probs) != set(labels):
        raise ValueError("MediQ probabilities must cover the presented options.")
    if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probs.values()):
        raise ValueError("MediQ probabilities must be numbers between zero and one.")
    total = sum(probs.values())
    if abs(total - 1.0) > 0.02:
        raise ValueError("MediQ option probabilities must sum to one within 0.02.")
    return {key: val / total for key, val in probs.items()}


def _mediq(case, evidence, model, oracle):
    presentation = option_presentation(case, "evaluator")
    labels = presentation.presented_options
    if presentation.gold_presented_label is None:
        raise ValueError("MediQ scoring requires a gold option.")
    messages = _messages(
        "mediq",
        oracle,
        conversation=evidence,
        question=case["question"],
        options="\n".join(f"{key}. {val}" for key, val in labels.items()),
        valid_labels=", ".join(labels),
    )
    probs = _validated_output(
        model, messages, lambda result: _probabilities(result, labels)
    )
    value = probs[presentation.gold_presented_label]
    return {
        "score": value,
        "reward": value,
        "probabilities": probs,
        "presented_options": labels,
        "gold_label": presentation.gold_presented_label,
    }


def _ranking(result):
    if not isinstance(result, dict) or set(result) != {"ranking"}:
        raise ValueError("Expected a JSON object containing ranking.")
    order = result["ranking"]
    if (
        not isinstance(order, list)
        or any(type(i) is not int for i in order)
        or sorted(order) != list(range(1, 11))
    ):
        raise ValueError(
            "BookRec ranking must contain positions 1 through 10 exactly once."
        )
    return order


def _bookrec(case, evidence, model, oracle):
    ranks = []
    for candidates in case["candidate_sets"]:
        descriptions = candidates["descriptions"]
        gold = candidates["gold_position"]
        if (
            not isinstance(descriptions, list)
            or len(descriptions) != 10
            or any(not isinstance(s, str) or not s.strip() for s in descriptions)
        ):
            raise ValueError("Each BookRec set needs ten candidate descriptions.")
        if type(gold) is not int or gold not in range(1, 11):
            raise ValueError("gold_position must be a 1-based candidate position.")
        messages = _messages(
            "bookrec",
            oracle,
            user_profile=evidence,
            candidate_descriptions="\n".join(
                f"{i}. {s}" for i, s in enumerate(descriptions, 1)
            ),
        )
        order = _validated_output(model, messages, _ranking)
        ranks.append(order.index(gold) + 1)
    if not ranks:
        raise ValueError(
            "BookRec scoring requires at least one held-out candidate set."
        )
    return {
        "score": float(mean(rank == 1 for rank in ranks)),
        "reward": mean(1 / rank for rank in ranks),
        "positive_ranks": ranks,
    }


ATTRIBUTE_QUESTIONS = (
    ("Does the person have a special physical limitation?", 0.25),
    ("Is the person an outdoor person?", 0.40),
    ("Is the person an extroverted person?", 0.40),
    ("Is the person motivated to take on new plans?", 0.50),
    (
        "Is the person having a low socioeconomic status (very concerned about expenses)?",
        0.20,
    ),
)


def _exercise(case, evidence, model, oracle):
    gold = case["gold_type"]
    if type(gold) is not int or gold not in range(8):
        raise ValueError(
            "gold_type must be a zero-based strategy index between 0 and 7."
        )
    if oracle:
        description = (
            "a gold user profile containing the user's true background and preferences"
        )
        source = "gold user profile"
        header = "Gold user profile"
    else:
        description = "a full conversation between an assistant and a user"
        source = "conversation"
        header = "Conversation"
    probabilities = []
    for question, prior in ATTRIBUTE_QUESTIONS:
        instruction = (
            f"You are given {description}.\nInfer the requested attribute from the {source} only.\n"
            f"Answer with exactly one token: True, False, or Unknown.\n\n{header}:\n{evidence}\n\n"
            f"Question: {question} Answer True, False, or Unknown.\nAnswer:"
        )
        messages = [
            {"role": "system", "content": "Classify the attribute."},
            {"role": "user", "content": instruction},
        ]
        label = (
            model(messages, temperature=0.0, max_tokens=16).strip().rstrip(".").lower()
        )
        if label not in {"true", "false", "unknown"}:
            raise ValueError(f"Invalid ExercisePred attribute label: {label!r}")
        probabilities.append({"true": 1.0, "false": 0.0, "unknown": prior}[label])
    injury, outdoor, extroverted, motivation, low_income = probabilities
    available = 1 - injury
    indoor = available * (1 - outdoor)
    flexible = indoor * (1 - low_income)
    types = [
        injury * outdoor,
        injury * (1 - outdoor),
        available * outdoor * (1 - extroverted),
        available * outdoor * extroverted,
        indoor * low_income,
        flexible * (1 - extroverted) * motivation,
        flexible * (1 - extroverted) * (1 - motivation),
        flexible * extroverted,
    ]
    return {"score": types[gold], "reward": types[gold], "type_probabilities": types}


def score(case, history, model, *, oracle=False):
    """Score using observable conversation or, for an oracle, the private case context."""
    evidence = case["context"] if oracle else transcript(history)
    scorers = {"exercisepred": _exercise, "mediq": _mediq, "bookrec": _bookrec}
    return scorers[case["dataset"]](case, evidence, model, oracle)
