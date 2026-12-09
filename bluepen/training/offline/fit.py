"""Single-device implementations of the three offline objectives."""

from contextlib import nullcontext
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


HINDSIGHT = (
    "\n\n=== HINDSIGHT CONTEXT ===\n"
    "[The following is a future user message. Use this to guide your answer to "
    "the user prompt.]\n"
)


def chat_ids(tokenizer, messages, generate=False):
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generate
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def question_logps(model, tokenizer, messages):
    """Score only interviewer responses in a full Qwen chat trajectory."""
    ids = chat_ids(tokenizer, messages)
    response_mask = [False] * len(ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = chat_ids(tokenizer, messages[:index], generate=True)
        through_response = chat_ids(tokenizer, messages[: index + 1])
        if (
            ids[: len(through_response)] != through_response
            or through_response[: len(prefix)] != prefix
        ):
            raise ValueError(
                "checkpoint's chat template must preserve the Qwen assistant prefix"
            )
        response_mask[len(prefix) : len(through_response)] = [True] * (
            len(through_response) - len(prefix)
        )
    ids = ids[-5000:]
    positions = [i for i, flag in enumerate(response_mask[-5000:]) if flag and i > 0]
    if not positions:
        raise ValueError(
            "trajectory has no assistant tokens inside the 5000-token training window"
        )
    return selected_logps(model, ids, positions)


def selected_logps(model, ids, positions):
    tokens = torch.tensor([ids], device=model.device)
    positions = torch.tensor(positions, device=model.device)
    logits = model(input_ids=tokens, use_cache=False).logits[0, positions - 1].float()
    return -F.cross_entropy(logits, tokens[0, positions], reduction="none")


def hindsight_logps(model, tokenizer, prompt, completion_ids):
    context = chat_ids(tokenizer, prompt, generate=True)[-3072:]
    tokens = context + completion_ids
    return selected_logps(model, tokens, range(len(context), len(tokens)))


def objective(method, example, model, reference, tokenizer):
    if method == "sft":
        return -question_logps(model, tokenizer, example["messages"]).mean()
    if method == "dpo":

        def preference(network):
            chosen = question_logps(network, tokenizer, example["chosen"]).sum()
            rejected = question_logps(network, tokenizer, example["rejected"]).sum()
            return chosen - rejected

        with torch.no_grad():
            reference_preference = preference(reference)
        return -F.logsigmoid(0.2 * (preference(model) - reference_preference))

    i = example["question_index"]
    messages = example["messages"]
    prompt = messages[:i]
    completion = tokenizer.encode(
        messages[i]["content"].rstrip(), add_special_tokens=False
    )
    completion = (completion + [tokenizer.eos_token_id])[:160]
    hindsight = [dict(m) for m in prompt]
    hindsight[-1]["content"] += HINDSIGHT + messages[i + 1]["content"].strip()
    with torch.no_grad():
        teacher = hindsight_logps(model, tokenizer, hindsight, completion)
    student = hindsight_logps(model, tokenizer, prompt, completion)
    return -((teacher - student).detach() * student).mean()


def train(args, examples):
    if args.output.exists():
        raise FileExistsError(f"choose a new checkpoint directory: {args.output}")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError(
            "use an instruction checkpoint with an EOS token and a chat template"
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32
    ).to(args.device)
    model.train()
    model.gradient_checkpointing_enable()
    reference = None
    if args.method == "dpo":
        reference = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32
        )
        reference.to(args.device).eval().requires_grad_(False)

    epochs = args.epochs or {"sft": 8, "dpo": 2, "sdpo": 1}[args.method]
    rate = {"sft": 8e-7, "dpo": 1e-7, "sdpo": 2e-6}[args.method]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=rate, weight_decay=0.01 if args.method == "dpo" else 0.0
    )
    updates = epochs * math.ceil(len(examples) / args.batch_size)
    warmup = 0.05 if args.method == "sdpo" else 0.01
    schedule = get_cosine_schedule_with_warmup(
        optimizer, math.ceil(warmup * updates) if updates > 1 else 0, updates
    )
    for epoch in range(epochs):
        rng.shuffle(examples)
        for start in range(0, len(examples), args.batch_size):
            batch = examples[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for example in batch:
                precision = nullcontext()
                if args.dtype == "bfloat16":
                    precision = torch.autocast(
                        torch.device(args.device).type, dtype=torch.bfloat16
                    )
                with precision:
                    loss = objective(args.method, example, model, reference, tokenizer)
                (loss / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            schedule.step()
        print(f"Finished epoch {epoch + 1}/{epochs}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        checkpoint = Path(stage) / "checkpoint"
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        checkpoint.rename(args.output)
