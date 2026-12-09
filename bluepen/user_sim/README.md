# Build a simulator case

Each case is a JSON object with a stable `id`, a `dataset`, and a private natural-language `context`. Start with the [MediQ](examples/mediq.json), [ExercisePred](examples/exercisepred.json), or [BookRec](examples/bookrec.json) example. The examples use invented records for a one-case run.

## MediQ

Take the question, answer choices, answer label and context from a MediQ record. Join a list of context sentences with spaces. Put the patient or case information in `context`, the question in `question`, the choices in an `options` object, and the source answer label in `answer_idx`. The interviewer receives the question and independently shuffled options. The simulated nurse receives the context and interview. The evaluator sees the conversation, question and its own ordering of the choices. Scoring maps the private answer label to that ordering. The oracle uses the full case context. [MediQ task description](https://openreview.net/forum?id=W4pIBQ7bAI)

## ExercisePred

Begin with the profile's physical limitation, indoor/outdoor preference, introversion/extroversion, socioeconomic status and motivation. Use the source backstory for `context`. For a new profile, use the included construction prompt and check the generated backstory against the five traits before using it.

```python
from bluepen.user_sim.exercise import backstory_prompt

profile = {
    "have_injuries_or_physical_limitations": True,
    "enjoy_outdoor_or_indoor_activities": "outdoorsy",
    "personality": "introverted",
    "socioeconomic_status": "medium",
    "motivation_on_plans": "highly motivated",
}
prompt = backstory_prompt(profile)  # send this prompt to your text model
```

Set `gold_type` to the zero-based strategy number. For a source record with a one-based `strategy_id`, subtract one. The following rules define the mapping, in order.

| Condition | Index |
| --- | --- |
| Physical limitation and prefers outdoors / indoors | 0 / 1 |
| No limitation, outdoors, introverted / extroverted | 2 / 3 |
| No limitation, indoors, low socioeconomic status | 4 |
| Remaining indoor introvert, high / low motivation | 5 / 6 |
| Remaining indoor extrovert | 7 |

The simulator sees the backstory. The evaluator classifies the five traits from the spoken transcript and combines their probabilities to score the gold strategy. An unknown trait uses its study prior. The oracle supplies the backstory directly to that same evaluator. [Exercise prediction task](https://openreview.net/forum?id=tVRtDIwDmQ)

## BookRec

Split readers across train and test before building cases from Amazon Books ratings, reviews and metadata. For the study protocol, hold out the ten latest distinct metadata-complete works rated 4 or 5 by a reader. Render the ten most recent interactions strictly before the earliest held-out positive into `context`, excluding held-out works. Include each title, optional author, rating, review and catalog description. Label catalog and personal evidence separately.

For each positive, choose nine works unseen by that reader, matching category and popularity as closely as possible. Deduplicate by title and primary author across all 100 candidates. Put ten strings in each `candidate_sets[].descriptions` list and record the positive's **one-based** `gold_position`. Place the positive once in each of positions 1–10 across the ten sets. Keep sets fixed across methods. The small example uses one set.

One candidate-blind interview serves all sets for the reader. The evaluator ranks each set from the transcript or, for the oracle, from the original reader history. The case score is mean Hit@1 and its training reward is mean reciprocal rank across sets. [Amazon Reviews 2023](https://aclanthology.org/2026.acl-long.147/)

## Simulator controls

The [grounded prompts](prompts.json) interpolate the hidden context, the observable transcript, and budgets for reading, sharing, and response length. The validator checks the model's reported request selection and verbatim support from the context. Only the final spoken response enters the interview. A malformed response is retried twice before the interaction fails.

To match behavior across methods, reuse the same case ID, `seed` (default 1234), and `robustness_run_idx` (default 0). Increment the run index for additional deterministic behavior draws. Supply integers 0–3 in `sim_willingness_to_read`, `sim_willingness_to_share`, and `length_constraint` to fix individual controls. The four length levels allow up to 10, 20, 45, and 80 words. The default of −1 draws each level deterministically.
