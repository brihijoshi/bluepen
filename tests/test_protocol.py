"""Exercise the public interview path with deterministic chat completions."""

import json
from unittest import TestCase
from unittest.mock import patch

from bluepen.cli import collect, load_cases
from bluepen.evaluation import score
from bluepen.protocol import STOP, interview, shaped_reward
from bluepen.training.offline import examples_for_group

QUESTION = "Where was it measured?"
REPLY = """Atomic request count: 1
Permitted request indices: [0]
Permitted request count: 1
Permitted request texts: ["Where was it measured?"]
Grounded fact count: 0
Response request dispositions: [ABSTAIN]
Response request supports: [[]]
Response word count: 3
Response: I don't know."""


class ProtocolTests(TestCase):
    def test_interviewer_and_simulator_visibility(self):
        case = load_cases("mediq")[0]

        def policy(messages, **kwargs):
            self.assertNotIn(case["context"], json.dumps(messages))
            self.assertIn(case["question"], messages[1]["content"])
            return STOP if len(messages) > 2 else QUESTION

        def simulator(messages, **kwargs):
            self.assertIn(case["context"], messages[-1]["content"])
            self.assertNotIn(case["question"], messages[-1]["content"])
            return REPLY

        run = interview(case, policy, simulator)
        self.assertEqual(run["turns"], 1)
        self.assertEqual(run["termination"], "stop")
        self.assertEqual(run["history"][-1]["content"], "I don't know.")
        self.assertEqual(run["messages"][-1]["content"], STOP)

    def test_refinement_and_profile(self):
        case = load_cases("mediq")[0]
        with patch("bluepen.protocol.respond", return_value="Yes."):
            for method, replies in (
                ("profile", [QUESTION, "{}", STOP]),
                (
                    "self-refine",
                    [
                        QUESTION,
                        "FEEDBACK: Shorten the question.\nVERDICT: REVISE",
                        "Where exactly?",
                        "VERDICT: ACCEPT",
                        STOP,
                        "VERDICT: ACCEPT",
                    ],
                ),
            ):
                responses = iter(replies)
                run = interview(
                    case, lambda *a, **k: next(responses), None, method=method
                )
                self.assertEqual(run["turns"], 1)
                self.assertEqual(run["termination"], "stop")
                if method == "self-refine":
                    self.assertEqual(run["history"][0]["content"], "Where exactly?")

    def test_collection_to_offline_training(self):
        case = load_cases("mediq")[0]

        def policy(messages, **kwargs):
            return STOP if len(messages) > 2 else QUESTION

        def external(messages, **kwargs):
            if case["context"] in messages[-1]["content"]:
                return REPLY
            return '{"probabilities":{"A":0.5,"B":0.5}}'

        group = dict(
            collect(case, policy, external), case_id=case["id"], dataset="mediq"
        )
        self.assertEqual(len(group["candidates"]), 8)
        self.assertTrue(
            all(c["valid"] and c["reward"] == 0.5 for c in group["candidates"])
        )
        self.assertEqual(len(list(examples_for_group(group, "sft"))), 1)
        self.assertEqual(len(list(examples_for_group(group, "sdpo"))), 8)

    def test_task_scores(self):
        for dataset, response, expected in [
            ("mediq", '{"probabilities":{"A":0.5,"B":0.5}}', (0.5, 0.5)),
            ("bookrec", '{"ranking":[1,3,2,4,5,6,7,8,9,10]}', (0, 0.5)),
            ("exercisepred", "Unknown", (0.1, 0.1)),
        ]:
            case = load_cases(dataset)[0]
            for oracle in (True, False):
                result = score(case, [], lambda *a, **k: response, oracle=oracle)
                self.assertAlmostEqual(result["score"], expected[0])
                self.assertAlmostEqual(result["reward"], expected[1])

    def test_stop_misuse_and_cap(self):
        case = load_cases("mediq")[0]
        bad = interview(case, lambda *a, **k: QUESTION + STOP, None)
        self.assertEqual((bad["termination"], bad["turns"]), ("invalid_stop", 0))
        with patch("bluepen.protocol.respond", return_value="Yes."):
            capped = interview(case, lambda *a, **k: QUESTION, None, max_turns=1)
        self.assertEqual((capped["termination"], capped["turns"]), ("limit", 1))
        self.assertAlmostEqual(shaped_reward(0.5, 20, "limit"), 0.14)
