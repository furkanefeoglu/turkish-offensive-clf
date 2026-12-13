"""Week 2: fine-tune BERTurk (dbmdz/bert-base-turkish-cased) for OFF/NOT classification.

Meant to run on a Kaggle GPU (torch + transformers are preinstalled there).
Every run is scored with the same evaluate() as the week-1 baselines, so the
numbers in results/ are directly comparable.

Run (from the repo root):
    PYTHONPATH=src python -m turkish_offensive_clf.finetune --seeds 42 43 44
    PYTHONPATH=src python -m turkish_offensive_clf.finetune --lr 3e-5 --seeds 42
    PYTHONPATH=src python -m turkish_offensive_clf.finetune --class-weight balanced --seeds 42
Quick smoke test (tiny subset, 1 epoch, result names start with "smoke_"):
    PYTHONPATH=src python -m turkish_offensive_clf.finetune --limit 500 --epochs 1 --seeds 1

Week 4 (final test-set evaluation, run once): same main setting, plus --eval-test, which
also scores the final model on test.parquet. The tag keeps these files apart from week 2:
    PYTHONPATH=src python -m turkish_offensive_clf.finetune --tag final --eval-test --seeds 42 43 44
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from turkish_offensive_clf.evaluate import RESULTS_DIR, evaluate

MODEL_ID = "dbmdz/bert-base-turkish-cased"
PREDS_DIR = RESULTS_DIR / "preds"


def find_data_dir(cli_value: str | None) -> Path:
    """Use --data-dir if given, else local data/processed, else search /kaggle/input."""
    if cli_value:
        return Path(cli_value)
    local = Path("data/processed")
    if (local / "train.parquet").exists():
        return local
    hits = glob.glob("/kaggle/input/**/train.parquet", recursive=True)
    if hits:
        return Path(hits[0]).parent
    raise FileNotFoundError("train.parquet not found: pass --data-dir")


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy (to push recall on the rare OFF class)."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.class_weights is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(outputs.logits.device))
        loss = loss_fn(outputs.logits.view(-1, 2), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    """Called after every epoch: lets us see the dev learning curve."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro")}


def run_name(args, seed: int) -> str:
    name = f"berturk_lr{args.lr:g}_cw{args.class_weight}_ep{args.epochs}_s{seed}"
    if args.tag:
        name = f"berturk_{args.tag}_" + name.removeprefix("berturk_")
    if args.limit:
        name = "smoke_" + name
    return name


def predict_and_save(trainer, ds, df: pd.DataFrame, name: str, split: str, extra: dict) -> dict:
    """Score the final model on one split, save results/<name>_<split>.json and the per-tweet preds."""
    logits = trainer.predict(ds).predictions
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float), dim=-1)[:, 1].numpy()
    preds = (probs >= 0.5).astype(int)  # fixed threshold 0.5 (week 3: tuning did not help)
    result = evaluate(df["label"].to_numpy(), preds, name, split, extra=extra)

    # Per-tweet probabilities: dev ones for error analysis (week 3), test ones for week 4.
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "text": df["text"], "label": df["label"], "prob_off": probs.round(4), "pred": preds,
    }).to_parquet(PREDS_DIR / f"{name}_{split}.parquet", index=False)
    return result


def train_one(args, seed: int, train_df: pd.DataFrame, dev_df: pd.DataFrame, tokenizer,
              test_df: pd.DataFrame | None = None) -> dict:
    set_seed(seed)  # python, numpy and torch RNGs -> same seed = same run
    name = run_name(args, seed)
    print(f"\n===== {name} =====")

    def tokenize(batch):
        # No padding here: DataCollatorWithPadding pads each batch to its own longest
        # tweet, which is much faster than padding everything to 128.
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    def to_ds(df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_pandas(df, preserve_index=False).map(tokenize, batched=True)
        return ds.rename_column("label", "labels").remove_columns(["text"])

    train_ds, dev_ds = to_ds(train_df), to_ds(dev_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: "NOT", 1: "OFF"}, label2id={"NOT": 0, "OFF": 1}
    )

    class_weights = None
    if args.class_weight == "balanced":
        # Same formula as sklearn's class_weight="balanced": n / (2 * count_c)
        counts = np.bincount(train_df["label"], minlength=2)
        class_weights = torch.tensor(len(train_df) / (2 * counts), dtype=torch.float)
        print(f"class weights NOT/OFF = {class_weights.tolist()}")

    # Kaggle "T4 x2" has 2 GPUs: Trainer splits each batch across them, so divide the
    # per-device batch to keep the effective batch size the same on every machine.
    n_gpu = max(1, torch.cuda.device_count())
    per_device_bs = max(1, args.batch_size // n_gpu)
    warmup_steps = int(args.warmup_ratio * args.epochs * np.ceil(len(train_df) / args.batch_size))

    training_args = TrainingArguments(
        output_dir=f"/tmp/checkpoints/{name}",
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs * 2,
        warmup_steps=warmup_steps,          # linear warm-up, then linear decay to 0
        weight_decay=args.weight_decay,
        eval_strategy="epoch",              # dev macro-F1 after every epoch (learning curve)
        save_strategy="no",                 # no checkpoints: saves disk + time
        logging_steps=100,
        fp16=torch.cuda.is_available(),     # mixed precision: ~2x faster on T4
        seed=seed,
        report_to="none",                   # no wandb etc.
        dataloader_num_workers=2,
    )
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )

    t0 = time.time()
    trainer.train()
    train_seconds = round(time.time() - t0, 1)

    # Final model (after the last epoch, NOT the best epoch: picking the best epoch on dev
    # and then reporting dev would be optimistic).
    curve = [round(h["eval_macro_f1"], 4) for h in trainer.state.log_history if "eval_macro_f1" in h]
    extra = {
        "base_model": args.model,
        "seed": seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "class_weight": args.class_weight,
        "dev_macro_f1_per_epoch": curve,
        "train_seconds": train_seconds,
        "gpu": f"{n_gpu}x {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "cpu",
    }
    result = predict_and_save(trainer, dev_ds, dev_df, name, "dev", extra)

    # Week 4: the same final model on the official test set. Nothing is tuned on these numbers.
    if test_df is not None:
        predict_and_save(trainer, to_ds(test_df), test_df, name, "test", extra)

    if args.save_model:
        out = Path("models") / name
        trainer.save_model(str(out))
        tokenizer.save_pretrained(str(out))
        print(f"model saved to {out}")

    del trainer, model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=128)  # EDA: 95% of tweets < 36 words
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    p.add_argument("--tag", default="", help="extra word in the run name, e.g. 128k")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--limit", type=int, default=0, help="use only N train / N dev rows (smoke test)")
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--eval-test", action="store_true",
                   help="week 4 only: also score the final model on test.parquet")
    args = p.parse_args()

    data_dir = find_data_dir(args.data_dir)
    train_df = pd.read_parquet(data_dir / "train.parquet")
    dev_df = pd.read_parquet(data_dir / "dev.parquet")
    # test.parquet is only read with --eval-test (week 4), so earlier weeks never touched it.
    test_df = pd.read_parquet(data_dir / "test.parquet") if args.eval_test else None
    if args.limit:
        train_df = train_df.sample(n=args.limit, random_state=0).reset_index(drop=True)
        dev_df = dev_df.sample(n=min(args.limit, len(dev_df)), random_state=0).reset_index(drop=True)
        if test_df is not None:
            test_df = test_df.sample(n=min(args.limit, len(test_df)), random_state=0).reset_index(drop=True)
    print(f"data: {data_dir}  train={len(train_df)}  dev={len(dev_df)}  "
          f"test={len(test_df) if test_df is not None else 'not used'}  "
          f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    scores = [train_one(args, seed, train_df, dev_df, tokenizer, test_df)["macro_f1"] for seed in args.seeds]

    if len(scores) > 1:
        print(f"\nmacro-F1 over {len(scores)} seeds: {np.mean(scores):.4f} ± {np.std(scores, ddof=1):.4f}  {scores}")


if __name__ == "__main__":
    main()
