"""Command line for evaluation and offline trajectory collection."""

import argparse
from contextlib import nullcontext
from importlib.resources import files
import json
import os
from pathlib import Path
import sys

from .client import Endpoint
from .evaluation import score
from .protocol import interview, shaped_reward

DATASETS = ("mediq", "exercisepred", "bookrec")


def load_cases(dataset, path=None):
    if path is None:
        example = files("bluepen.user_sim").joinpath("examples", f"{dataset}.json")
        cases = [json.loads(example.read_text())]
    elif path.suffix == ".jsonl":
        cases = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
    else:
        case = json.loads(path.read_text())
        cases = case if isinstance(case, list) else [case]
    if not cases or any(case["dataset"] != dataset for case in cases):
        raise ValueError(f"Expected at least one {dataset} case")
    if len({str(case["id"]) for case in cases}) != len(cases):
        raise ValueError("Case identifiers must be unique")
    return cases


def evaluate(case, args, policy, external):
    if args.method == "oracle":
        run = {"history": [], "turns": None, "termination": "oracle"}
    else:
        run = interview(
            case,
            policy,
            external,
            method=args.method,
            max_turns=args.max_turns,
            refine_iterations=args.refine_iterations,
        )
        del run["messages"]
    metrics = score(case, run["history"], external, oracle=args.method == "oracle")
    return {**run, **metrics, "method": args.method}


def collect(case, policy, external):
    candidates = []
    for _ in range(8):
        for attempt in range(3):
            try:
                run = interview(case, policy, external)
                metrics = score(case, run["history"], external)
                break
            except (ValueError, OSError, RuntimeError):
                if attempt == 2:
                    raise
        reason = run["termination"]
        candidates.append(
            {
                "messages": run["messages"],
                "turns": run["turns"],
                "termination": reason,
                "raw_reward": metrics["reward"],
                "score": metrics["score"],
                "reward": shaped_reward(metrics["reward"], run["turns"], reason),
                "valid": reason != "invalid_stop",
            }
        )
    return {"candidates": candidates}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bluepen")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="Interview and score a case")
    evaluation.add_argument(
        "--method",
        choices=("prompted", "profile", "self-refine", "oracle"),
        default="prompted",
    )
    evaluation.add_argument("--max-turns", type=int, default=20)
    evaluation.add_argument("--refine-iterations", type=int, default=5)
    evaluation.add_argument(
        "--runs", type=int, default=1, help="Simulator control draws per case"
    )
    collection = commands.add_parser(
        "collect", help="Sample eight training trajectories per case"
    )
    for p in (evaluation, collection):
        p.add_argument("--dataset", choices=DATASETS, required=True)
        p.add_argument(
            "--cases",
            type=Path,
            required=p is collection,
            help="JSON case, JSON array, or JSONL file",
        )
        p.add_argument("--output", type=Path, help="New JSONL file (default: stdout)")
        p.add_argument("--policy-url", default=os.getenv("BLUEPEN_POLICY_URL"))
        p.add_argument("--policy-model", default=os.getenv("BLUEPEN_POLICY_MODEL"))
        p.add_argument("--external-url", default=os.getenv("BLUEPEN_EXTERNAL_URL"))
        p.add_argument("--external-model", default=os.getenv("BLUEPEN_EXTERNAL_MODEL"))
    args = parser.parse_args(argv)
    if not args.external_url or not args.external_model:
        parser.error(
            "Set --external-url and --external-model for the simulator/evaluator"
        )
    external = Endpoint(
        args.external_url,
        args.external_model,
        os.getenv("BLUEPEN_EXTERNAL_KEY"),
        disable_thinking=True,
    )
    policy = None
    if getattr(args, "method", None) != "oracle":
        if not args.policy_url or not args.policy_model:
            parser.error("Set --policy-url and --policy-model for the interviewer")
        policy = Endpoint(
            args.policy_url, args.policy_model, os.getenv("BLUEPEN_POLICY_KEY")
        )
    runs = getattr(args, "runs", 1)
    if (
        min(runs, getattr(args, "max_turns", 20), getattr(args, "refine_iterations", 5))
        < 1
    ):
        parser.error("Run and turn counts must be positive")
    cases = load_cases(args.dataset, args.cases)
    score_sum = turn_sum = turn_count = count = 0
    with (
        args.output.open("x", encoding="utf-8")
        if args.output
        else nullcontext(sys.stdout)
    ) as out:
        for case in cases:
            for i in range(runs):
                draw = {
                    **case,
                    "robustness_run_idx": case.get("robustness_run_idx", 0) + i,
                }
                if args.command == "collect":
                    row = collect(draw, policy, external)
                else:
                    row = evaluate(draw, args, policy, external)
                    score_sum += row["score"]
                    count += 1
                    if row["turns"] is not None:
                        turn_sum += row["turns"]
                        turn_count += 1
                row.update(
                    case_id=str(case["id"]),
                    dataset=args.dataset,
                    run=draw["robustness_run_idx"],
                )
                print(
                    json.dumps(row, ensure_ascii=False, allow_nan=False),
                    file=out,
                    flush=True,
                )
    if count:
        summary = {
            "evaluations": count,
            "score_x100": 100 * score_sum / count,
            "mean_turns": turn_sum / turn_count if turn_count else None,
        }
        print(json.dumps(summary), file=sys.stderr)
