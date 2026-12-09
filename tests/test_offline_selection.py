import unittest

from bluepen.training.offline import examples_for_group


class OfflineSelectionTest(unittest.TestCase):
    def setUp(self):
        self.group = {"case_id": "demo", "dataset": "mediq", "candidates": []}
        for i, reward in enumerate([0, 1, 2, 4, 4, 3, 2, 9]):
            messages = [
                {"role": "system", "content": "Ask."},
                {"role": "user", "content": "Begin."},
                {"role": "assistant", "content": f"Question {i}?"},
                {"role": "user", "content": "Yes."},
                {"role": "assistant", "content": "[END_OF_CONVERSATION]"},
            ]
            self.group["candidates"].append(
                {"messages": messages, "reward": reward, "valid": i != 7}
            )

    def test_valid_reward_ranking_and_ties(self):
        rows = list(examples_for_group(self.group, "sft"))
        self.assertEqual(rows[0]["messages"][2]["content"], "Question 3?")
        pairs = list(examples_for_group(self.group, "dpo"))
        self.assertEqual(
            [row["rejected"][2]["content"] for row in pairs],
            ["Question 0?", "Question 1?", "Question 2?"],
        )
        self.assertTrue(all(pair["chosen"] == rows[0]["messages"] for pair in pairs))

    def test_sdpo_uses_all_answered_questions(self):
        examples = list(examples_for_group(self.group, "sdpo"))
        self.assertEqual(len(examples), 8)
        self.assertTrue(all(ex["question_index"] == 2 for ex in examples))

    def test_equal_rewards_do_not_generate_pairs(self):
        for candidate in self.group["candidates"]:
            candidate["reward"] = 1
        self.assertEqual(list(examples_for_group(self.group, "dpo")), [])

    def test_rejects_incomplete_collection(self):
        self.group["candidates"].pop()
        with self.assertRaisesRegex(ValueError, "eight"):
            list(examples_for_group(self.group, "sft"))
