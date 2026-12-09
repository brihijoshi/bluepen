"""Full-weight SFT, DPO and off-policy SDPO from collected interviews."""

import argparse
from pathlib import Path

from . import load_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sft", "dpo", "sdpo"))
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument(
        "--inspect", action="store_true", help="Only count selected examples"
    )
    parser.add_argument(
        "--model", help="Initial checkpoint. Use the task's SFT checkpoint for DPO."
    )
    parser.add_argument(
        "--output", type=Path, help="New directory for the trained checkpoint"
    )
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Examples per update, accumulated individually",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("batch size and epochs must be positive")
    if not args.inspect and not (args.model and args.output):
        parser.error("training requires --model and --output")
    examples = load_examples(args.candidates, args.method)
    print(f"Selected {len(examples)} {args.method} examples")
    if not args.inspect:
        from .fit import train

        train(args, examples)


if __name__ == "__main__":
    main()
