import json
import os
import sys
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from router import TicketRouter  # noqa: E402

# Local model by default; on Hugging Face Spaces we'll point MODEL_PATH at the Hub (Phase 8)
MODEL = os.getenv("MODEL_PATH", str(ROOT / "models" / "distilbert"))
router = TicketRouter(model_path=MODEL, config_path=str(ROOT / "config" / "routing.json"))

URGENCY = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}
COLUMNS = ["text", "decision", "team", "urgency", "intent", "confidence"]


# ---------- Tab 1: single ticket ----------
def triage_one(text):
    if not text or not text.strip():
        return "Type a customer message first."
    r = router.route([text])[0]
    if r["auto_routed"]:
        badge = "## ✅ Auto-routed"
    else:
        badge = "## ⚠️ Sent to human review\n_The model isn't confident enough, so a person should check it._"
    return f"""{badge}

| | |
|---|---|
| **Team** | {r['team']} |
| **Urgency** | {URGENCY[r['urgency']]} |
| **Intent** | `{r['intent']}` |
| **Confidence** | {r['confidence']:.0%} (auto-route needs ≥ {router.threshold:.0%}) |
"""


# ---------- Tab 2: batch ----------
def triage_batch(pasted, file):
    if file:
        df = pd.read_csv(file)
        if "text" not in df.columns:
            raise gr.Error("Your CSV needs a column called 'text'.")
        texts = df["text"].dropna().astype(str).tolist()
    else:
        texts = [t.strip() for t in (pasted or "").splitlines() if t.strip()]
    if not texts:
        raise gr.Error("Paste tickets (one per line) or upload a CSV.")
    texts = texts[:300]  # keep the demo fast

    res = pd.DataFrame(router.route(texts))[COLUMNS]
    n, human = len(res), int((~res["decision"].eq("Auto-routed")).sum())
    high = int(res["urgency"].eq("high").sum())

    summary = f"### {n} tickets → {n - human} auto-routed · {human} need human review · {high} high urgency\n\n"
    summary += "| Team | Tickets |\n|---|---|\n"
    summary += "\n".join(f"| {t} | {c} |" for t, c in res["team"].value_counts().items())

    out_path = os.path.join(tempfile.gettempdir(), "triaged_tickets.csv")
    res.to_csv(out_path, index=False)
    return summary, res, out_path


# ---------- Tab 3: model report ----------
final = json.loads((ROOT / "reports" / "final_results.json").read_text())
bitext_base = json.loads((ROOT / "reports" / "baseline_metrics.json").read_text())
bitext_bert = json.loads((ROOT / "reports" / "distilbert_metrics.json").read_text())

REPORT = f"""
## How good is it?

| Model | Bitext benchmark | Realistic messages (150, hand-written) |
|---|---|---|
| TF-IDF + Logistic Regression | {bitext_base['accuracy']:.1%} | {final['baseline_accuracy']:.1%} |
| DistilBERT (fine-tuned) | {bitext_bert['test_accuracy']:.1%} | **{final['distilbert_accuracy']:.1%}** |

**Key finding:** both models score ~99% on the benchmark, but the benchmark is templated text.
On realistic, messy messages the baseline drops to {final['baseline_accuracy']:.0%}. Fine-tuning DistilBERT
recovers {(final['distilbert_accuracy'] - final['baseline_accuracy']) * 100:.0f} points.

## Human-in-the-loop routing
Confidence is calibrated (label smoothing + temperature scaling) and a threshold of
**{final['threshold']:.0%}** was tuned on a separate dev set, never on the test set.

| | |
|---|---|
| Tickets auto-routed | {final['auto_routed_share']:.0%} |
| Accuracy on auto-routed tickets | **{final['auto_routed_accuracy']:.0%}** |
| Off-topic messages sent to a human | {final['off_topic_sent_to_human']:.0%} |

## Limitations (honest)
- Training data is synthetic (Bitext); team & urgency are rule-based from the intent.
- The realistic test/dev messages were hand-written, not real customer tickets.
- English only, 27 intents.
"""


# ---------- Layout ----------
EXAMPLES = [
    "I was charged twice for my order, fix this ASAP!!",
    "where is my package, it's been a week",
    "how do I change the delivery address for order 48213",
    "I forgot my password and can't log in",
    "can you recommend a good pizza place nearby",
]

with gr.Blocks(title="TicketSense AI") as demo:
    gr.Markdown("# 🎫 TicketSense AI\nAutomatic customer-support ticket triage: **intent → team → urgency**, "
                "with low-confidence tickets sent to a human.")

    with gr.Tab("Single ticket"):
        inp = gr.Textbox(label="Customer message", lines=3, placeholder="Type a support message...")
        btn = gr.Button("Triage", variant="primary")
        out = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=inp)
        btn.click(triage_one, inp, out)
        inp.submit(triage_one, inp, out)

    with gr.Tab("Batch"):
        pasted = gr.Textbox(label="Paste tickets (one per line)", lines=6, value="\n".join(EXAMPLES))
        file = gr.File(label="...or upload a CSV with a 'text' column", file_types=[".csv"], type="filepath")
        bbtn = gr.Button("Triage all", variant="primary")
        summary = gr.Markdown()
        table = gr.Dataframe(wrap=True)
        download = gr.File(label="Download results")
        bbtn.click(triage_batch, [pasted, file], [summary, table, download])

    with gr.Tab("Model report"):
        gr.Markdown(REPORT)

if __name__ == "__main__":
    demo.launch()
    