"""Slime custom objective for response-aligned critique targets."""

import math
from statistics import mean, stdev


def normalize(args, samples):
    """Normalize rewards within user and weight trajectories with usable questions."""
    size = args.n_samples_per_prompt
    if size < 2 or len(samples) % size:
        raise ValueError("GRPO needs complete groups with at least two trajectories")
    rewards = [float(sample.get_reward_value(args)) for sample in samples]
    advantages = []
    for start in range(0, len(rewards), size):
        group = rewards[start : start + size]
        baseline, scale = mean(group), stdev(group) + 1e-6
        advantages.extend((r - baseline) / scale for r in group)
    active = sum(bool(sample.train_metadata["questions"]) for sample in samples)
    for sample in samples:
        sample.train_metadata["trajectory_mass"] = len(samples) / max(active, 1)
    return rewards, advantages


def with_tail(log_probs):
    import torch

    mass = torch.logsumexp(log_probs, dim=-1, keepdim=True).clamp(max=-1e-7)
    return torch.cat((log_probs, (-torch.expm1(mass)).log()), dim=-1)


def question_jsd(logits, target):
    import torch
    from megatron.core import parallel_state

    if parallel_state.get_tensor_model_parallel_world_size() > 1:
        from megatron.core.tensor_parallel.mappings import (
            gather_from_tensor_model_parallel_region,
        )

        logits = gather_from_tensor_model_parallel_region(logits)
    ids = torch.as_tensor(target["ids"], dtype=torch.long, device=logits.device)
    student = with_tail(logits.float().log_softmax(-1).gather(-1, ids))
    teacher = with_tail(logits.new_tensor(target["log_probs"], dtype=torch.float32))
    mixture = torch.logaddexp(student, teacher) - math.log(2)
    divergence = student.exp() * (student - mixture) + teacher.exp() * (
        teacher - mixture
    )
    return 0.5 * divergence.sum(-1).mean()


def loss(args, batch, logits, sum_of_sample_mean):
    """GRPO on policy tokens plus equally weighted, question-only symmetric JSD."""
    from slime.backends.megatron_utils.loss import get_responses, policy_loss_function

    pg, metrics = policy_loss_function(args, batch, logits, sum_of_sample_mean)
    responses = get_responses(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        max_seq_lens=batch.get("max_seq_lens"),
        apply_temperature=False,
    )
    auxiliary = pg.new_zeros(())
    for (response, _), sample in zip(responses, batch["metadata"], strict=True):
        targets = sample["questions"]
        for target in targets:
            start = target["start"]
            end = start + len(target["ids"])
            auxiliary = auxiliary + question_jsd(response[start:end], target) * (
                sample["trajectory_mass"] / len(targets)
            )
    total = pg + 0.1 * auxiliary
    return total, {
        **metrics,
        "loss": total.detach(),
        "question_jsd": auxiliary.detach(),
    }
