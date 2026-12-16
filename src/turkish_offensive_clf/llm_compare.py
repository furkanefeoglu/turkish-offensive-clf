"""Week 5: zero-shot and few-shot Gemini on the same splits, scored with the same evaluate().

No training: Gemini reads the OffensEval definition (and, in few-shot mode, 8 fixed labelled
tweets from train) and labels each tweet OFF or NOT. Tweets are sent in batches of 25 with ids,
and the answer is forced into JSON with a schema.

Protocol (fixed before running):
  1. dev, zero-shot and few-shot   -> pick the better mode on dev macro-F1
  2. test, that mode only, once    -> the number that goes into the README
The prompt is not edited after seeing test numbers.

Run (needs GEMINI_API_KEY in .env, like the RAG project):
    uv run python -m turkish_offensive_clf.llm_compare --limit 100           # smoke test, ~1 min
    uv run python -m turkish_offensive_clf.llm_compare --mode zero
    uv run python -m turkish_offensive_clf.llm_compare --mode few
    uv run python -m turkish_offensive_clf.llm_compare --mode <best> --split test

Answers are cached in results/llm_cache/<name>.jsonl, so an interrupted run continues where
it stopped and a finished run costs nothing to re-score.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from turkish_offensive_clf.evaluate import RESULTS_DIR, evaluate

DATA = Path("data/processed")
CACHE_DIR = RESULTS_DIR / "llm_cache"
PREDS_DIR = RESULTS_DIR / "preds"
DEFAULT_MODEL = "gemini-3.7-flash"  # pinned (not *-latest) so the result is reproducible
N_SHOTS = 8                         # 4 OFF + 4 NOT, drawn once from train with a fixed seed
SEED = 0

# Paraphrase of the OffensEval 2020 (Zampieri et al.) annotation guideline for subtask A.
INSTRUCTIONS = """You label Turkish tweets for the OffensEval 2020 shared task (subtask A).

OFF (offensive): the tweet contains any form of non-acceptable language (profanity, swearing,
vulgar words) or a targeted offense, veiled or direct: insults, threats, slurs, mockery or
demeaning language aimed at a person, a group or others.
NOT (not offensive): everything else, including strong criticism, anger or disagreement
expressed without insults or profanity.

User mentions are replaced by @USER. Label every tweet independently.
Return one item per tweet, with the same id, and label "OFF" or "NOT"."""


class Item(BaseModel):
    id: int
    label: str  # "OFF" | "NOT"


def few_shot_block(train: pd.DataFrame) -> str:
    off = train[train["label"] == 1].sample(N_SHOTS // 2, random_state=SEED)
    not_ = train[train["label"] == 0].sample(N_SHOTS // 2, random_state=SEED)
    shots = pd.concat([off, not_]).sample(frac=1, random_state=SEED)  # mix the order
    lines = [f'- "{r.text}" -> {"OFF" if r.label else "NOT"}' for r in shots.itertuples()]
    return "Labelled examples:\n" + "\n".join(lines)


def build_prompt(batch: pd.DataFrame, examples: str) -> str:
    tweets = [{"id": int(i), "text": t} for i, t in zip(batch.index, batch["text"])]
    parts = [INSTRUCTIONS]
    if examples:
        parts.append(examples)
    parts.append("Tweets (one JSON object per line):\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in tweets))
    return "\n\n".join(parts)


def ask(client, model: str, prompt: str, retries: int = 5) -> list[Item]:
    """One request; waits and retries on rate limits (429) and overload (503)."""
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=list[Item],
                ),
            )
            return resp.parsed or []
        except errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(2 ** attempt * 3)  # 3, 6, 12, 24 s
                continue
            raise
    return []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--mode", choices=["zero", "few"], default="zero")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--workers", type=int, default=4, help="parallel requests")
    p.add_argument("--limit", type=int, default=0, help="only N random tweets (smoke test)")
    args = p.parse_args()

    load_dotenv()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    df = pd.read_parquet(DATA / f"{args.split}.parquet").reset_index(drop=True)
    if args.limit:
        df = df.sample(n=args.limit, random_state=SEED)
    examples = few_shot_block(pd.read_parquet(DATA / "train.parquet")) if args.mode == "few" else ""

    name = f"gemini_{args.mode}"
    if args.limit:
        name = "smoke_" + name
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{name}_{args.split}.jsonl"
    labels: dict[int, str] = {}
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            labels[row["id"]] = row["label"]
    todo = df[~df.index.isin(labels.keys())]
    print(f"{name} | {args.split}: {len(df)} tweets, {len(labels)} cached, {len(todo)} to ask {args.model}")

    batches = [todo.iloc[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    t0 = time.time()

    def run(batch: pd.DataFrame) -> list[Item]:
        items = ask(client, args.model, build_prompt(batch, examples))
        return [it for it in items if it.id in batch.index]  # ignore invented ids

    with ThreadPoolExecutor(max_workers=args.workers) as pool, cache_file.open("a", encoding="utf-8") as f:
        for n, items in enumerate(pool.map(run, batches), start=1):
            for it in items:
                labels[it.id] = it.label.strip().upper()
                f.write(json.dumps({"id": it.id, "label": labels[it.id]}) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(batches):
                print(f"  {n}/{len(batches)} batches, {time.time() - t0:.0f}s")

    # Tweets Gemini skipped or answered with something else count as NOT (and are reported).
    pred_labels = [labels.get(i) for i in df.index]
    n_missing = sum(lab not in ("OFF", "NOT") for lab in pred_labels)
    preds = [1 if lab == "OFF" else 0 for lab in pred_labels]

    evaluate(df["label"].to_numpy(), preds, name, args.split, extra={
        "llm": args.model, "mode": args.mode, "n_shots": N_SHOTS if args.mode == "few" else 0,
        "batch_size": args.batch_size, "n_missing_answers": n_missing,
        "seconds": round(time.time() - t0, 1),
    })
    if n_missing:
        print(f"WARNING: {n_missing} tweets got no valid answer (counted as NOT). Run the same command "
              f"again to retry the skipped ones; report the final number in experiments.md.")
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": df["text"], "label": df["label"], "pred": preds}).to_parquet(
        PREDS_DIR / f"{name}_{args.split}.parquet", index=False)


if __name__ == "__main__":
    main()
