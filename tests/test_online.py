"""Check live actor token bookkeeping without a distributed Slime runtime."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bluepen.protocol import STOP
from bluepen.training.online.objective import normalize
from bluepen.training.online.rollout import Actor


class CharacterTokenizer:
    all_special_ids = []

    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


class OnlineTests(unittest.TestCase):
    def test_actor_only_rewards_sampled_tokens(self):
        args = SimpleNamespace(
            hf_checkpoint="unused", sglang_router_ip="localhost", sglang_router_port=1
        )
        with patch(
            "bluepen.training.online.rollout.tokenizer_for",
            return_value=CharacterTokenizer(),
        ):
            actor = Actor(args, {})
        generated = iter(["Which form?", STOP])

        def sample(tokens, params, **kwargs):
            reply = next(generated)
            return {
                "text": reply,
                "meta_info": {
                    "output_token_logprobs": [[-0.2, ord(c), None] for c in reply]
                },
            }

        actor.request = sample
        messages = [
            {"role": "system", "content": "Interview."},
            {"role": "user", "content": "Start."},
        ]
        first = actor(messages, temperature=0.7, max_tokens=128)
        messages = messages + [
            {"role": "assistant", "content": first},
            {"role": "user", "content": "Paper."},
        ]
        actor(messages, temperature=0.7, max_tokens=128)
        self.assertEqual(len(actor.mask), len(actor.log_probs))
        masked = "".join(
            chr(x)
            for x, flag in zip(actor.tokens[-len(actor.mask) :], actor.mask)
            if flag
        )
        self.assertEqual(masked, "Which form?" + STOP)

    def test_advantages_are_group_relative(self):
        data = []
        for reward, questions in [(0, []), (1, [{}]), (0.5, [{}]), (0.5, [{}])]:
            sample = Mock(train_metadata={"questions": questions})
            sample.get_reward_value.return_value = reward
            data.append(sample)
        _, advantages = normalize(SimpleNamespace(n_samples_per_prompt=2), data)
        self.assertAlmostEqual(advantages[0], -advantages[1])
        self.assertGreater(advantages[1], 0)
        self.assertEqual(advantages[2:], [0, 0])
        self.assertAlmostEqual(data[1].train_metadata["trajectory_mass"], 4 / 3)
