import json
import os
import numpy as np
import pandas as pd
import torch
from predictors import DistilBertPredictor
from preprocess import clean_text

TARGET_ACCURACY = 0.75   # auto-routed tickets must be at least this accurate

predictor = DistilBertPredictor()
id2label = predictor.model.config.id2label
label2id = predictor.model.config.label2id

dev = pd.read_csv("data/realworld/realworld_dev.csv")
in_scope = (dev["intent"] != "out_of_scope").values

# Raw model scores (logits) for every dev message
enc = predictor.tokenizer(
    [clean_text(t) for t in dev["text"]],
    truncation=True, max_length=64, padding=True, return_tensors="pt",
)
with torch.no_grad():
    logits = predictor.model(**enc).logits.numpy()


def softmax(z, T):
    z = z / T                              # temperature: T > 1 softens confidence
    z = z - z.max(axis=1, keepdims=True)   # for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# 1) Temperature scaling: find T that makes confidences most honest (lowest NLL)
y = dev.loc[in_scope, "intent"].map(label2id).values


def nll(T):
    p = softmax(logits[in_scope], T)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()


temps = np.round(np.arange(0.5, 5.01, 0.1), 2)
T = float(temps[np.argmin([nll(t) for t in temps])])
print(f"Best temperature: T = {T}   (NLL {nll(1.0):.3f} at T=1 -> {nll(T):.3f})")

# 2) Try thresholds: confidence >= threshold -> auto-route, else -> human
probs = softmax(logits, T)
pred = np.array([id2label[i] for i in probs.argmax(axis=1)])
conf = probs.max(axis=1)
correct = pred == dev["intent"].values   # off-topic messages are never "correct" if auto-routed

rows = []
for th in np.round(np.arange(0.0, 0.96, 0.05), 2):
    auto = conf >= th
    rows.append({
        "threshold": th,
        "auto_routed": auto.mean(),
        "auto_accuracy": correct[auto].mean() if auto.any() else np.nan,
        "off_topic_to_human": (~auto[~in_scope]).mean(),
    })
table = pd.DataFrame(rows)
print(table.to_string(index=False, formatters={
    "auto_routed": "{:.0%}".format,
    "auto_accuracy": "{:.0%}".format,
    "off_topic_to_human": "{:.0%}".format,
}))

# 3) Rule fixed in advance: lowest threshold whose auto-routed accuracy meets the target
ok = table[table["auto_accuracy"] >= TARGET_ACCURACY]
chosen = ok.iloc[0] if len(ok) else table.iloc[-1]
print(f"\nChosen threshold: {chosen['threshold']} -> auto-routes {chosen['auto_routed']:.0%} "
      f"at {chosen['auto_accuracy']:.0%} accuracy, sends {chosen['off_topic_to_human']:.0%} of off-topic to humans")

os.makedirs("config", exist_ok=True)
with open("config/routing.json", "w") as f:
    json.dump({
        "temperature": T,
        "threshold": float(chosen["threshold"]),
        "target_auto_accuracy": TARGET_ACCURACY,
        "tuned_on": "data/realworld/realworld_dev.csv",
    }, f, indent=2)
print("Saved config/routing.json")