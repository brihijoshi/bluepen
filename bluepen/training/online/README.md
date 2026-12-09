# Train BluePen or GRPO

Use the Qwen2.5-7B-Instruct actor and the same external chat service used for evaluation. Slime manages the live actor, optimizer, and SGLang rollout engine. BluePen also uses that actor for retrospective critique and teacher scoring before each policy update.

## Set up the training node

1. Install Slime, Megatron, Ray, and SGLang in a GPU environment following [Slime's setup instructions](https://github.com/THUDM/slime/tree/fec3da9b). The integration targets Slime revision `fec3da9b`. Install BluePen in the same environment with `pip install .`.
2. Set `SLIME_ROOT`, `HF_CHECKPOINT`, and `REF_LOAD` to absolute paths. The latter two are the Qwen checkpoint in Transformers format and its Slime-converted Megatron distributed checkpoint. Slime's model-conversion instructions cover this preparation.
3. For BluePen, apply the bundled patch once from the BluePen repository. It carries response-aligned teacher metadata from the rollout worker to the loss batch.

```bash
git -C "$SLIME_ROOT" apply "$PWD/bluepen/training/online/slime-metadata.patch"
```

Start a single-node Ray cluster (`ray start --head`) with the training GPUs visible. Run the frozen simulator/evaluator service on separate GPUs. Set `BLUEPEN_EXTERNAL_URL`, `BLUEPEN_EXTERNAL_MODEL`, and its optional `BLUEPEN_EXTERNAL_KEY` as for evaluation. Use a local, trusted Ray cluster because workers receive the endpoint credentials.

## Run a recipe

Run from the BluePen repository with a training split in the public case format. The destination is a new directory for Megatron checkpoints.

```bash
bash bluepen/training/online/train.sh bluepen mediq mediq-train.jsonl runs/mediq-bluepen
bash bluepen/training/online/train.sh grpo mediq mediq-train.jsonl runs/mediq-grpo
```

Use `exercisepred` or `bookrec` and the matching case file for the other tasks. The shared task scorer supplies the exercise strategy probability, MediQ answer probability, or BookRec mean reciprocal rank for training. Evaluation reports Hit@1 for BookRec. Both trainers shape the reward using the same stop and turn penalties as trajectory collection.

The default recipe samples eight conversations per user for eight users per update and runs 100 updates. Set `GPUS` and `TP` for the GPU count and tensor-parallel width. For a smoke run, use `CASES_PER_UPDATE=1 SAMPLES_PER_CASE=2 UPDATES=1 SAVE_INTERVAL=1`. Set `RAY_JOB_ADDRESS` if the dashboard uses a different address. Convert saved Megatron checkpoints to Transformers format with Slime's export utility and serve the exported model at the evaluation policy endpoint.

Slime applies GRPO to sampled interviewer tokens, including its stopping decision. Simulator and chat formatting tokens have zero policy loss. BluePen adds a symmetric Jensen–Shannon divergence term with coefficient 0.1. Each completed question gets a private critique from the pre-update actor. The same actor scores the sampled question under its decision-time prefix plus that critique. The loss compares distributions over the teacher's top 64 tokens plus the remaining probability mass, with equal weight per usable trajectory, then per question, then per question token.
