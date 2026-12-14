from __future__ import annotations

import argparse
import json

from reasoner import FrozenQwenReasoner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    reasoner = FrozenQwenReasoner(args.model, args.device)
    reasoner.load()
    result = reasoner.answer("Facts: The robin is blue. Query: The robin is blue.")
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()

