"""Gradio demo: paste a Turkish tweet, get P(offensive) from the fine-tuned BERTurk model."""
import os

import gradio as gr
from transformers import pipeline

MODEL_ID = os.getenv("MODEL_ID", "furkanefeoglu/berturk-offensive-tr")
clf = pipeline("text-classification", model=MODEL_ID, top_k=None)  # top_k=None -> both labels

EXAMPLES = [
    "Bugün hava çok güzel, sahilde yürüyüş yaptık.",
    "@USER sen tam bir salaksın, konuşma artık",
    "Hakem rezaletti, maç boyunca hep onlara çaldı.",           # harsh but not insulting (common false alarm)
    "Ne bileyim sen hastayım deyince ben de veteriner okumaya karar verdim",  # sarcasm (often missed)
]


def classify(text: str) -> dict:
    if not text.strip():
        return {}
    scores = clf([text], truncation=True, max_length=128)[0]  # list in -> one list of {label, score} per text
    names = {"OFF": "Offensive (OFF)", "NOT": "Not offensive (NOT)"}
    return {names[s["label"]]: s["score"] for s in scores}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=3, label="Turkish tweet", placeholder="Bir tweet yazın..."),
    outputs=gr.Label(label="Prediction"),
    examples=EXAMPLES,
    title="Turkish Offensive Language Detector",
    description=(
        "BERTurk fine-tuned on OffensEval 2020 Turkish. Test macro-F1 **0.811** "
        "(TF-IDF baseline 0.759, best shared-task system 0.826). "
        "It catches profanity reliably but misses many sarcastic or implicit insults, and it sometimes flags "
        "harsh criticism. [Code and error analysis](https://github.com/furkanefeoglu/turkish-offensive-clf)"
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
