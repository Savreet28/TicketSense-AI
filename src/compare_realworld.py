import json
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from predictors import BaselinePredictor, DistilBertPredictor

df = pd.read_csv("data/realworld/realworld_test.csv")
in_scope = df[df["intent"] != "out_of_scope"].copy()
oos = df[df["intent"] == "out_of_scope"]

results = {}
for predictor in [BaselinePredictor(), DistilBertPredictor()]:
    preds, conf = predictor.predict(in_scope["text"].tolist())
    _, oos_conf = predictor.predict(oos["text"].tolist())
    correct = in_scope["intent"].values == pd.Series(preds).values

    results[predictor.name] = {
        "accuracy": round(accuracy_score(in_scope["intent"], preds), 4),
        "macro_f1": round(f1_score(in_scope["intent"], preds, average="macro", zero_division=0), 4),
        "avg_conf_right": round(float(conf[correct].mean()), 4),
        "avg_conf_wrong": round(float(conf[~correct].mean()), 4),
        "avg_conf_out_of_scope": round(float(oos_conf.mean()), 4),
    }

    if isinstance(predictor, DistilBertPredictor):
        mistakes = in_scope[~correct].assign(
            pred=pd.Series(preds).values[~correct], confidence=conf[~correct]
        ).sort_values("confidence", ascending=False)

table = pd.DataFrame(results).T
print(table.to_string())

print(f"\nDistilBERT's most confident mistakes (of {len(mistakes)}):")
for _, r in mistakes.head(8).iterrows():
    print(f"  {r['confidence']:4.0%}  {r['text'][:48]!r:51} true={r['intent']:22} pred={r['pred']}")

with open("reports/realworld_comparison.json", "w") as f:
    json.dump(results, f, indent=2)
mistakes[["text", "intent", "pred", "confidence"]].to_csv(
    "reports/distilbert_realworld_mistakes.csv", index=False
)
print("\nSaved reports/realworld_comparison.json and DistilBERT mistakes CSV")
