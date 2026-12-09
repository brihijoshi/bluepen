# Offline baselines

Collect a separate training corpus for each dataset with the prompted policy. Each JSONL row contains a `dataset`, a `case_id`, and eight `candidates` in sampling order. Each candidate stores the policy's complete chat `messages`, its shaped training `reward`, and a boolean `valid` flag. Preserve the policy's initial prompt and any sampled stop response. Keep held-out evaluation cases in a separate file.

| Method | Examples used | Initial model | Recipe |
| --- | --- | --- | --- |
| SFT | Highest-reward valid dialogue per case | Base instruct model | 8 epochs, learning rate 8e-7 |
| DPO | Best valid dialogue paired with each of the three lowest valid dialogues having a strictly lower reward | Same dataset's SFT checkpoint, also frozen as the reference | 2 epochs, learning rate 1e-7, beta 0.2 |
| Off-policy SDPO | Every question followed by a user reply across all eight dialogues, including answered turns in low-reward or invalid trajectories | Base instruct model | 1 epoch, learning rate 2e-6 |

SFT and DPO score interviewer tokens. Equal rewards break ties in sampling order. For SDPO the current policy scores each logged question twice. The teacher also sees the next user reply. The detached tokenwise difference in log probability weights the student update. A terminal stop with no user reply contributes no tuple.

Install the offline dependencies with `python -m pip install -e '.[offline]'`. From the repository root, run the following commands with a training corpus and sufficient GPU memory.

```sh
python -m bluepen.training.offline sft --candidates train.jsonl --inspect
python -m bluepen.training.offline sft --candidates train.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct --output checkpoints/mediq-sft --device cuda --dtype bfloat16
python -m bluepen.training.offline dpo --candidates train.jsonl \
  --model checkpoints/mediq-sft --output checkpoints/mediq-dpo --device cuda --dtype bfloat16
python -m bluepen.training.offline sdpo --candidates train.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct --output checkpoints/mediq-sdpo --device cuda --dtype bfloat16
```

The single-device trainer accumulates 64 examples per update and saves a Transformers checkpoint after the last epoch. DPO keeps an additional frozen model in memory. Model parameters and optimizer updates use float32, and the optional bfloat16 setting enables mixed-precision forward passes. Use a new output directory for every run. For a small smoke run, set `--epochs 1 --batch-size 1` and supply one complete candidate group.
