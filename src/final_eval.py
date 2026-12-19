"""FINAL evaluation on the frozen real-world test set. Run once, for the README/resume numbers."""
import json
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from predictors import BaselinePredictor
from router import TicketRouter

df = pd.read_csv("data/realworld/realworld_test.csv")
in_scope = df[df["intent"] != "out_of_scope"]
oos = df[df["intent"] == "out_of_scope"]

# 1) Model accuracy on in-scope messages: baseline vs DistilBERT
base_preds, _ = BaselinePredictor().predict(in_scope["text"].tolist())
router = TicketRouter()
res = pd.DataFrame(router.route(in_scope["text"].tolist()))
res["true"] = in_scope["intent"].values
res["correct"] = res["intent"] == res["true"]

# 2) Routing: what happens with the human-review threshold
auto = res[res["auto_routed"]]
oos_res = pd.DataFrame(router.route(oos["text"].tolist()))

final = {
    "test_set": "data/realworld/realworld_test.csv (150 msgs, frozen)",
    "baseline_accuracy": round(accuracy_score(in_scope["intent"], base_preds), 4),
    "distilbert_accuracy": round(res["correct"].mean(), 4),
    "distilbert_macro_f1": round(f1_score(res["true"], res["intent"], average="macro", zero_division=0), 4),
    "threshold": router.threshold,
    "auto_routed_share": round(len(auto) / len(res), 4),
    "auto_routed_accuracy": round(auto["correct"].mean(), 4) if len(auto) else None,
    "off_topic_sent_to_human": round((~oos_res["auto_routed"]).mean(), 4),
}
for k, v in final.items():
    print(f"{k:26} {v}")

with open("reports/final_results.json", "w") as f:
    json.dump(final, f, indent=2)