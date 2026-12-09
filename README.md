# BluePen

This is the code and associated datasets for the paper titled 

>[Learning How to Ask: Closing the User Information Gap through Multi-Turn Interactions. *Brihi Joshi, Yanchen Liu, Xiang Ren, Swabha Swayamdipta*]()

BluePen trains an interviewer to ask for information that improves a downstream prediction and to stop when it has enough. The same interview protocol supports ExercisePred, MediQ, and BookRec.

## Run a MediQ interview

Install with Python 3.10 or later. Point the client at two OpenAI-compatible chat completion servers. The interviewer uses the policy endpoint. The simulated user and frozen evaluator use the external endpoint, which should support disabling thinking through the chat template.

```sh
python -m pip install -e .
export BLUEPEN_POLICY_URL=http://localhost:8000/v1
export BLUEPEN_POLICY_MODEL=Qwen/Qwen2.5-7B-Instruct
export BLUEPEN_EXTERNAL_URL=http://localhost:8001/v1
export BLUEPEN_EXTERNAL_MODEL=Qwen3.8-27B
bluepen evaluate --dataset mediq
```

Use the model identifiers advertised by your servers. If they require authentication, set `BLUEPEN_POLICY_KEY` and `BLUEPEN_EXTERNAL_KEY`. The example uses the base policy and an included fictional case. The interviewer sees a question and answer choices, asks a simulated nurse for case details, and can emit `[END_OF_CONVERSATION]` after any reply. The frozen evaluator reads the interview and assigns probabilities to the choices.

The JSON output contains the spoken history, termination reason, completed question–reply pairs, and task score. The stop marker ends the interview without counting as a turn. The default cap is 20 turns. A summary on stderr reports the mean score on the paper’s 0–100 scale.

## Prepare cases and evaluate a policy

Start with the prompts, field mappings, and worked cases in the [simulator guide](bluepen/user_sim/README.md). Supply held-out cases as JSONL, one case per line. Keep the same cases and simulator control draws across methods.

| Dataset | What the interviewer learns | Evaluation metric |
| --- | --- | --- |
| `exercisepred` | Personal circumstances relevant to exercise | Probability of the gold exercise strategy |
| `mediq` | Case details from a simulated nurse | Self-reported probability of the gold answer |
| `bookrec` | Reusable reading preferences | Hit@1 across candidate sets |

```sh
bluepen evaluate --dataset bookrec --cases test.jsonl --runs 5 --output results.jsonl
```

Select `--method profile` for a structured profile updated after each reply, `--method self-refine` for iterative critique and revision by the policy, or `--method oracle` for direct evaluation using private case information. To evaluate a trained model, serve its checkpoint as the policy and run the default interview with the same external endpoint.

## Train

For **SFT, DPO, and off-policy SDPO**, collect eight conversations per training case. The three methods share this corpus. SFT selects the best valid conversation, DPO starts from the task’s SFT checkpoint and pairs best with lower-reward conversations, and SDPO learns from logged questions and the replies they elicited.

```sh
bluepen collect --dataset mediq --cases train-cases.jsonl --output train.jsonl
python -m bluepen.training.offline sft --candidates train.jsonl --inspect
```

Install the optional dependencies and run a trainer using the [offline recipes](bluepen/training/offline/README.md).

**GRPO and BluePen** sample conversations from the current policy. BluePen also trains on turn-level critique from the pre-update policy. BookRec’s training reward is mean reciprocal rank. Long interviews incur a turn penalty. The [online training guide](bluepen/training/online/README.md) covers the Slime setup and launch commands.


