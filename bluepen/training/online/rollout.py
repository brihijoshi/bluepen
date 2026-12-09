"""Slime rollout callbacks using the same simulator and scorer as evaluation."""

import asyncio
from functools import lru_cache
import json
import os
from urllib.request import Request, urlopen

from bluepen.client import Endpoint
from bluepen.evaluation import score
from bluepen.protocol import interview, shaped_reward
from bluepen.user_sim import transcript

from .critique import INSTRUCTIONS, TEACHER_GUIDANCE


@lru_cache(maxsize=1)
def tokenizer_for(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


class Actor:
    """Keep exactly the generated token ids while masking chat-template and user tokens."""

    def __init__(self, args, params):
        self.tokenizer = tokenizer_for(args.hf_checkpoint)
        self.url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
        self.params = params
        self.tokens = []
        self.mask = []
        self.log_probs = []
        self.decisions = []
        self.previous_prefix = ""

    def request(self, input_ids, params, **options):
        payload = {"input_ids": input_ids, "sampling_params": params, **options}
        request = Request(
            self.url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
        )
        with urlopen(request, timeout=300) as response:
            return json.load(response)

    def render(self, messages):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def __call__(self, messages, *, temperature, max_tokens):
        prefix = self.render(messages)
        if not self.decisions:
            self.prompt = prefix
            self.tokens.extend(self.encode(prefix))
        else:
            if not prefix.startswith(self.previous_prefix):
                raise ValueError("The interview chat template rewrote an earlier turn")
            environment = self.encode(prefix[len(self.previous_prefix) :])
            self.tokens.extend(environment)
            self.mask.extend([0] * len(environment))
            self.log_probs.extend([0.0] * len(environment))
        params = {
            **self.params,
            "temperature": temperature,
            "max_new_tokens": max_tokens,
        }
        result = self.request(self.tokens, params, return_logprob=True)
        text = result["text"].strip()
        entries = result["meta_info"]["output_token_logprobs"]
        # A stop id can be present in the scored sequence but stripped from text.
        # The next chat-template suffix contains it. Store it only once.
        if len(entries) > 1 and entries[-1][1] in self.tokenizer.all_special_ids:
            entries = entries[:-1]
        if not entries:
            raise ValueError("SGLang returned no sampled tokens")
        ids = [int(row[1]) for row in entries]
        self.decisions.append((messages, len(self.mask), ids))
        self.tokens.extend(ids)
        self.mask.extend([1] * len(ids))
        self.log_probs.extend(float(row[0]) for row in entries)
        self.previous_prefix = prefix + text
        return text

    def targets(self, case, history):
        targets = []
        for i in range(len(history) // 2):
            prefix, start, token_ids = self.decisions[i]
            question = history[2 * i]["content"]
            dataset = case["dataset"]
            if dataset == "exercisepred":
                review = "Completed interview:\n" + transcript(history)
            else:
                review = (
                    "Decision-time conversation prefix:\n"
                    + transcript(history[: 2 * i])
                    + "\nHighlighted question and immediate outcome:\n"
                    + transcript(history[2 * i : 2 * i + 2])
                    + "\nLater conversation (hindsight evidence only):\n"
                    + transcript(history[2 * i + 2 :])
                )
            report = (
                f"Observable task:\n{prefix[1]['content']}\n{review}\n"
                f"QUESTION TO REVIEW (turn {i + 1}): {question}\n{INSTRUCTIONS[dataset]}"
            )
            critic = [
                {
                    "role": "system",
                    "content": prefix[0]["content"]
                    + "\nPrivate simulator context for retrospective review:\n"
                    + str(case["context"]),
                },
                {"role": "user", "content": report},
            ]
            critique = self.request(
                self.encode(self.render(critic)),
                {"temperature": 0.0, "max_new_tokens": 160},
            )["text"].strip()
            if not critique:
                continue
            teacher = prefix + [
                {
                    "role": "system",
                    "content": TEACHER_GUIDANCE[dataset] + "\nCritique: " + critique,
                }
            ]
            query = self.encode(self.render(teacher)) + token_ids
            response = self.request(
                query,
                {"temperature": 0.0, "max_new_tokens": 0},
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=64,
            )
            rows = response["meta_info"]["input_top_logprobs"][-len(token_ids) :]
            if len(rows) != len(token_ids) or any(not r or len(r) != 64 for r in rows):
                raise ValueError(
                    "Missing response-aligned top-64 teacher probabilities"
                )
            targets.append(
                {
                    "start": start,
                    "ids": [[item[1] for item in row] for row in rows],
                    "log_probs": [[item[0] for item in row] for row in rows],
                }
            )
        return targets


def rollout(args, sample, sampling_params, evaluation):
    actor = Actor(args, sampling_params)
    external = Endpoint(
        os.environ["BLUEPEN_EXTERNAL_URL"],
        os.environ["BLUEPEN_EXTERNAL_MODEL"],
        os.getenv("BLUEPEN_EXTERNAL_KEY"),
        disable_thinking=True,
    )
    case = sample.metadata["case"]
    result = interview(
        case, actor, external, temperature=sampling_params.get("temperature", 0.7)
    )
    metrics = score(case, result["history"], external)
    sample.reward = shaped_reward(
        metrics["reward"], result["turns"], result["termination"]
    )
    sample.tokens = actor.tokens
    sample.response_length = len(actor.mask)
    sample.prompt = actor.prompt
    sample.response = actor.tokenizer.decode(actor.tokens[-sample.response_length :])
    sample.loss_mask = actor.mask
    sample.rollout_log_probs = actor.log_probs
    sample.status = type(sample).Status.COMPLETED
    if os.environ["BLUEPEN_TRAIN_METHOD"] == "bluepen" and not evaluation:
        sample.train_metadata = {"questions": actor.targets(case, result["history"])}
    return sample


async def generate(args, sample, sampling_params, evaluation=False):
    return await asyncio.to_thread(rollout, args, sample, sampling_params, evaluation)


async def reward(args, sample, **kwargs):
    return sample.reward
