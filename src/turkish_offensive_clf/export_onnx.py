"""Export the published model to ONNX (+ 8-bit quantized) for the browser demo (transformers.js).

Hugging Face Spaces with Gradio are paid now, so the demo is a free *static* Space that runs the model
in the visitor's browser with transformers.js. transformers.js loads `onnx/model_quantized.onnx` from
the model repo, so this script creates that file and uploads it next to the PyTorch weights.

Run once (CPU is enough, ~5 min; log in first with: uvx --from huggingface_hub hf auth login):
    uv run --with torch --with transformers --with onnx --with onnxscript --with onnxruntime ^
        python -m turkish_offensive_clf.export_onnx
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import HfApi
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ID = "furkanefeoglu/berturk-offensive-tr"
OUT = Path("models/onnx")
CHECK = ["Bugün hava çok güzel, sahilde yürüyüş yaptık.", "@USER sen tam bir salaksın, konuşma artık"]
NAMES = ["input_ids", "attention_mask", "token_type_ids"]


def export(model, enc, path: Path) -> None:
    args = tuple(enc[n] for n in NAMES)
    axes = {n: {0: "batch", 1: "sequence"} for n in NAMES} | {"logits": {0: "batch"}}
    try:  # classic exporter: the well-tested path for BERT
        torch.onnx.export(model, args, str(path), input_names=NAMES, output_names=["logits"],
                          dynamic_axes=axes, opset_version=17, dynamo=False)
    except Exception as e:  # newer torch versions may only have the dynamo exporter
        print(f"classic exporter failed ({type(e).__name__}: {e}); trying dynamo exporter")
        batch, seq = torch.export.Dim("batch"), torch.export.Dim("sequence", max=512)
        torch.onnx.export(model, args, str(path), input_names=NAMES, output_names=["logits"],
                          dynamic_shapes=tuple({0: batch, 1: seq} for _ in NAMES), dynamo=True,
                          external_data=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-upload", action="store_true")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(REPO_ID)
    model = AutoModelForSequenceClassification.from_pretrained(REPO_ID).eval()
    model.config.return_dict = False  # export a plain tuple -> single "logits" output
    enc = tok(CHECK, padding=True, return_tensors="pt")

    OUT.mkdir(parents=True, exist_ok=True)
    fp32, q8 = OUT / "model.onnx", OUT / "model_quantized.onnx"
    with torch.no_grad():
        export(model, enc, fp32)
        ref = model(**enc)[0].numpy()
    quantize_dynamic(str(fp32), str(q8), weight_type=QuantType.QInt8)

    # Check: ONNX gives the same logits as PyTorch, and the 8-bit model the same labels.
    feed = {n: enc[n].numpy() for n in NAMES}
    for f in (fp32, q8):
        out = ort.InferenceSession(str(f)).run(["logits"], feed)[0]
        print(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB  max |diff| {np.abs(out - ref).max():.4f}  "
              f"labels {out.argmax(-1).tolist()} (PyTorch {ref.argmax(-1).tolist()})")
        assert (out.argmax(-1) == ref.argmax(-1)).all(), "labels differ from PyTorch"
    assert np.abs(ort.InferenceSession(str(fp32)).run(["logits"], feed)[0] - ref).max() < 1e-3

    if not args.no_upload:
        HfApi().upload_folder(repo_id=REPO_ID, folder_path=str(OUT), path_in_repo="onnx",
                              commit_message="Add ONNX export for transformers.js")
        print(f"uploaded to https://huggingface.co/{REPO_ID}/tree/main/onnx")


if __name__ == "__main__":
    main()
