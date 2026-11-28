"""Sample ADRs for the second human evaluation and build the rating datasets.

Design:
  - 18 test ADRs drawn at random (90% confidence, 20% margin of error, N = 870;
    the formula gives n = 17, rounded up to 18 so it splits evenly across models).
  - 6 ADRs per model (Gemma-3-4b, Qwen3-30B, Gemini-2.5-Flash). For each ADR, all four
    approaches (Prompting, RAFG, Finetuning, DRAFT) come from the SAME model, so approach
    and model are not confounded.
  - The same 18 ADRs are used for both tasks (CD and TB) and shown to every rater.

Outputs (in this directory):
  sampled_keys.json      {model: [keys]} plus the flat ordered list
  cd_18_samples.jsonl    PrimaryKey, Model, Context, Decision, Prompting, Finetuning, RAFG, DRAFT
  tb_18_samples.jsonl    PrimaryKey, Model, Title, Body, Prompting, Finetuning, RAFG, DRAFT

Usage:
  python HumanEval2/sample.py
"""

import json
import math
import random
from pathlib import Path

SEED = 42
N_PER_MODEL = 6
MODELS = ["Gemma-3-4b", "Qwen3-30B", "Gemini-2.5-Flash"]
APPROACHES = ["Prompting", "Finetuning", "RAFG", "DRAFT"]

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
TEST_PATH = ROOT / "Data" / "ADR-data" / "test.jsonl"

# Result file per (approach, model, task), relative to the repo root.
FILES = {
    "CD": {
        "Gemma-3-4b": {
            "Prompting": "Prompting/Results/gemma-3-4b-it-CDtest-results.jsonl",
            "Finetuning": "Finetune/Results/gemma-3-4b-it_CDtest.jsonl",
            "RAFG": "RAFG/Results/gemma-3-4b-it-CDtest.jsonl",
            "DRAFT": "DRAFT/Results/gemma-3-4b-it-CDtest.jsonl",
        },
        "Qwen3-30B": {
            "Prompting": "Prompting/Results/Qwen3-30B-A3B-Instruct-2507-CDtest-results.jsonl",
            "Finetuning": "Finetune/Results/qwen3-30b-a3b-instruct-CDtest.jsonl",
            "RAFG": "RAFG/Results/Qwen3-30B-A3B-Instruct-2507-CDtest-results.jsonl",
            "DRAFT": "DRAFT/Results/qwen3-30b-a3b-instruct-CDtest.jsonl",
        },
        "Gemini-2.5-Flash": {
            "Prompting": "Prompting/Results/gemini-2.5-flash_CDtest.jsonl",
            "Finetuning": "Finetune/Results/gemini-2.5-flash_CDtest.jsonl",
            "RAFG": "RAFG/Results/gemini-2.5-flash_CDtest.jsonl",
            "DRAFT": "DRAFT/Results/gemini-2.5-flash_CDtest.jsonl",
        },
    },
    "TB": {
        "Gemma-3-4b": {
            "Prompting": "Prompting/Results/gemma-3-4b-it-TBtest-results.jsonl",
            "Finetuning": "Finetune/Results/gemma-3-4b-it-TBtest.jsonl",
            "RAFG": "RAFG/Results/gemma-3-4b-it-TBtest.jsonl",
            "DRAFT": "DRAFT/Results/gemma-3-4b-it-TBtest.jsonl",
        },
        "Qwen3-30B": {
            "Prompting": "Prompting/Results/Qwen3-30B-A3B-Instruct-2507-TBtest-results.jsonl",
            "Finetuning": "Finetune/Results/qwen3-30b-a3b-instruct-TBtest.jsonl",
            "RAFG": "RAFG/Results/Qwen3-30B-A3B-Instruct-2507-TBtest-results.jsonl",
            "DRAFT": "DRAFT/Results/qwen3-30b-a3b-instruct-TBtest.jsonl",
        },
        "Gemini-2.5-Flash": {
            "Prompting": "Prompting/Results/gemini-2.5-flash_TBtest.jsonl",
            "Finetuning": "Finetune/Results/gemini-2.5-flash_TBtest.jsonl",
            "RAFG": "RAFG/Results/gemini-2.5-flash_TBtest.jsonl",
            "DRAFT": "DRAFT/Results/gemini-2.5-flash_TBtest.jsonl",
        },
    },
}
OUTPUT_FIELD = {"CD": "Decision", "TB": "Body"}
SOURCE_FIELDS = {"CD": ("Context", "Decision"), "TB": ("Title", "Body")}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_size(N, z=1.645, e=0.20, p=0.5):
    n0 = z**2 * p * (1 - p) / e**2
    return math.ceil(n0 / (1 + (n0 - 1) / N))


def main():
    test = {r["PrimaryKey"]: r for r in load_jsonl(TEST_PATH)}
    keys = sorted(test)
    n_total = N_PER_MODEL * len(MODELS)
    print(f"Test ADRs: {len(keys)}; formula sample size: {sample_size(len(keys))}; using {n_total}")

    rng = random.Random(SEED)
    sampled = rng.sample(keys, n_total)
    assignment = {m: sampled[i * N_PER_MODEL:(i + 1) * N_PER_MODEL] for i, m in enumerate(MODELS)}

    for task in ("CD", "TB"):
        src_in, src_out = SOURCE_FIELDS[task]
        records = []
        for model, model_keys in assignment.items():
            outputs = {}
            for approach in APPROACHES:
                rows = load_jsonl(ROOT / FILES[task][model][approach])
                outputs[approach] = {r["PrimaryKey"]: r[OUTPUT_FIELD[task]] for r in rows}
            for k in model_keys:
                rec = {"PrimaryKey": k, "Model": model,
                       src_in: test[k][src_in], src_out: test[k][src_out]}
                for approach in APPROACHES:
                    out = outputs[approach].get(k)
                    if out is None or not str(out).strip():
                        raise ValueError(f"Missing {task} output: {approach}/{model}/key {k}")
                    rec[approach] = out
                records.append(rec)
        path = OUT_DIR / f"{task.lower()}_{n_total}_samples.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} records to {path.name}")

    with open(OUT_DIR / "sampled_keys.json", "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "keys": sampled, "by_model": assignment}, f, indent=2)
    print("Assignment:", json.dumps(assignment))


if __name__ == "__main__":
    main()
