"""Build the first-person backstory prompt from a structured ExercisePred profile."""

import json

NO_EXERCISE_STRATEGY_LEAKAGE_INSTRUCTION = (
    "Do not mention exercise, workouts, fitness, gyms, trainers, exercise equipment, "
    "walking, parks, yoga, tai chi, jogging, hiking, team sports, or group exercise "
    "classes. Do not describe the person's fitness, physical capability, exercise "
    "history, or current activity level. "
    "Non-exercise social activities are allowed and encouraged when they fit the "
    "personality—for example book clubs, choir, community volunteering, hosting "
    "dinners, board-game groups, theater groups, and neighborhood gatherings."
)


def _critical_trait_statements(profile: dict) -> list[str]:
    injury = bool(profile["have_injuries_or_physical_limitations"])
    activity = str(profile["enjoy_outdoor_or_indoor_activities"]).strip().lower()
    personality = str(profile["personality"]).strip().lower()
    socioeconomic_status = str(profile["socioeconomic_status"]).strip().lower()
    motivation = str(profile["motivation_on_plans"]).strip().lower()

    injury_statement = (
        "The person has physical limitations."
        if injury
        else "The person has no injuries or physical limitations."
    )
    if socioeconomic_status == "low":
        socioeconomic_statement = (
            "The person's budget is tight and expenses are a significant concern."
        )
    elif socioeconomic_status == "medium":
        socioeconomic_statement = (
            "The person has a stable, moderate income: they can cover ordinary needs "
            "and some extras but are not wealthy."
        )
    else:
        socioeconomic_statement = "The person is financially well-off and ordinary expenses are not a concern."

    return [
        injury_statement,
        f"The person clearly prefers {activity} activities and settings.",
        f"The person is {personality}; show this through consistent social behavior.",
        socioeconomic_statement,
        f"The person is {motivation} when following through on new plans.",
    ]


def backstory_prompt(profile: dict) -> str:
    required_traits = "\n".join(
        f"- {statement}" for statement in _critical_trait_statements(profile)
    )
    return (
        "Write a natural first-person backstory for a simulated exercise-recommendation "
        "interview. There is no sentence limit. Prioritize fidelity over cramming every "
        "profile field into the story; secondary biographical details may be omitted. "
        "Aim for roughly 180-260 words, but do not sacrifice any required fact to meet "
        "that target.\n\n"
        "The backstory MUST state each of these five facts clearly and unambiguously:\n"
        f"{required_traits}\n\n"
        "Personality must be behaviorally supported, not merely attached as an adjective. "
        "For an extroverted person, include at least two concrete, non-exercise examples "
        "of enjoying social interaction that agree with the profile's hobbies or community "
        "life. For an introverted person, describe a preference for solitude or small "
        "familiar groups without implying social incapacity.\n"
        "Do not invent a diagnosis or specific injury when the profile only supplies a "
        "boolean physical-limitation value. When there is no limitation, say only that "
        "the person has no injuries or physical limitations—do not turn that into a "
        "broader claim about fitness, capability, or activity level. Do not reveal or "
        "discuss the recommendation options or the rule used to label this person.\n"
        f"{NO_EXERCISE_STRATEGY_LEAKAGE_INSTRUCTION}\n"
        f"Profile:\n{json.dumps(profile, ensure_ascii=True)}\n"
        'Return JSON only with schema: {"backstory": "..."}.'
    )
