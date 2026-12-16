import json
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from preprocess import clean_text

model = joblib.load("models/baseline.joblib")
df = pd.read_csv("data/realworld/realworld_test.csv")
df["clean"] = df["text"].apply(clean_text)   # same cleaning the API will use

# The model only knows the 27 intents, so score it on in-scope messages
in_scope = df[df["intent"] != "out_of_scope"].copy()
probs = model.predict_proba(in_scope["clean"])
in_scope["pred"] = model.classes_[probs.argmax(axis=1)]
in_scope["confidence"] = probs.max(axis=1)

accuracy = accuracy_score(in_scope["intent"], in_scope["pred"])
macro_f1 = f1_score(in_scope["intent"], in_scope["pred"], average="macro", zero_division=0)

right = in_scope[in_scope["intent"] == in_scope["pred"]]
wrong = in_scope[in_scope["intent"] != in_scope["pred"]]

# Out-of-scope: how confident is the model on messages it should NOT handle?
oos = df[df["intent"] == "out_of_scope"]
oos_conf = model.predict_proba(oos["clean"]).max(axis=1)

print(f"In-scope messages: {len(in_scope)}")
print(f"Real-world accuracy: {accuracy:.4f}")
print(f"Real-world macro-F1: {macro_f1:.4f}")
print(f"Avg confidence when RIGHT: {right['confidence'].mean():.0%}")
print(f"Avg confidence when WRONG: {wrong['confidence'].mean():.0%}")
print(f"Avg confidence on out-of-scope: {oos_conf.mean():.0%}")

print(f"\nMost confident mistakes (of {len(wrong)}):")
for _, r in wrong.sort_values("confidence", ascending=False).head(10).iterrows():
    print(f"  {r['confidence']:4.0%}  {r['text'][:50]!r:53} true={r['intent']:24} pred={r['pred']}")

# Save results for the README and the DistilBERT comparison later
wrong[["text", "intent", "pred", "confidence"]].to_csv(
    "reports/baseline_realworld_mistakes.csv", index=False
)
with open("reports/baseline_realworld_metrics.json", "w") as f:
    json.dump({
        "model": "tfidf_logreg", "split": "realworld_150",
        "accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4),
        "avg_conf_right": round(right["confidence"].mean(), 4),
        "avg_conf_wrong": round(wrong["confidence"].mean(), 4),
        "avg_conf_out_of_scope": round(oos_conf.mean(), 4),
    }, f, indent=2)
print("\nSaved reports/baseline_realworld_metrics.json and mistakes CSV")