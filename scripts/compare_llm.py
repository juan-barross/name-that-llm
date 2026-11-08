import argparse
import json
from pathlib import Path

import numpy as np

from ntl.blend import blend_score, search_weights
from ntl.data import load
from ntl.validation import folds

RUNS = Path(__file__).resolve().parents[1] / "runs"


def fold_members(valid_index: np.ndarray) -> dict[str, np.ndarray]:
    return {
        path.stem.removeprefix("oof_"): np.load(path)[valid_index] for path in sorted(RUNS.glob("oof_*.npy"))
    }


def compare(llm: np.ndarray, members: dict[str, np.ndarray], labels: np.ndarray) -> dict:
    linear = {name: round(blend_score([p], [1.0], labels), 4) for name, p in members.items()}
    names = [*members, "llm"]
    weights, score = search_weights([*members.values(), llm], labels)
    return {
        "llm": round(blend_score([llm], [1.0], labels), 4),
        "melhor_linear": max(linear.values()),
        "blend": {name: weight for name, weight in zip(names, weights, strict=True) if weight},
        "blend_dobra": round(score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara o LLM na dobra 0 com os modelos lineares")
    parser.add_argument("proba", type=Path)
    parser.add_argument("--experimento", default="qwen3_4b_lora")
    parser.add_argument("--dobra", type=int, default=0)
    args = parser.parse_args()
    train = load("train")
    valid_index = folds(train["prompt_id"])[args.dobra][1]
    result = compare(np.load(args.proba), fold_members(valid_index), train["model"].to_numpy()[valid_index])
    line = json.dumps({"experimento": args.experimento, "dobra": args.dobra, **result}, ensure_ascii=False)
    print(line)
    with open(RUNS / "experimentos.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
