import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from router import TicketRouter  # noqa: E402

LOCAL_MODEL = ROOT / "models" / "distilbert"
HUB_MODEL = "savreet28/ticketsense-distilbert"  # used when the local model isn't there (e.g. in the cloud)

URGENCY = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}
COLUMNS = ["text", "decision", "team", "urgency", "intent", "confidence"]
EXAMPLES = [
    "my payment keeps failing at checkout",
    "I want to cancel my order right now",
    "I forgot my password and can't log in",
    "do you ship to Canada?",
    "this is the worst service ever, I want to complain",
    "can you recommend a good pizza place nearby",
]

st.set_page_config(page_title="TicketSense AI", page_icon="🎫", layout="wide")


@st.cache_resource(show_spinner="Loading model (first visit takes ~30 s)...")
def load_router():
    model = str(LOCAL_MODEL) if LOCAL_MODEL.exists() else HUB_MODEL
    return TicketRouter(model_path=model, config_path=str(ROOT / "config" / "routing.json"))


router = load_router()

st.title("🎫 TicketSense AI")
st.markdown("Automatic customer-support ticket triage: **intent → team → urgency**, "
            "with low-confidence tickets sent to a human.")

tab_single, tab_batch, tab_report = st.tabs(["Single ticket", "Batch", "Model report"])

# ---------- Tab 1: single ticket ----------
with tab_single:
    def use_example(text):
        st.session_state.ticket = text

    st.write("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        col.button(ex[:32] + "…", on_click=use_example, args=(ex,), key=f"ex_{ex}")

    text = st.text_area("Customer message", key="ticket", height=100,
                        placeholder="Type a support message and press Ctrl+Enter...")
    st.button("Triage", type="primary")

    if text and text.strip():
        r = router.route([text])[0]
        if r["auto_routed"]:
            st.success("✅ **Auto-routed**")
        else:
            st.warning("⚠️ **Sent to human review**: the model isn't confident enough, so a person should check it.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Team", r["team"])
        c2.metric("Urgency", URGENCY[r["urgency"]])
        c3.metric("Intent", r["intent"])
        c4.metric("Confidence", f"{r['confidence']:.0%}")
        st.caption(f"Auto-routing needs confidence ≥ {router.threshold:.0%}")

# ---------- Tab 2: batch ----------
with tab_batch:
    pasted = st.text_area("Paste tickets (one per line)", value="\n".join(EXAMPLES), height=160)
    file = st.file_uploader("...or upload a CSV with a 'text' column", type="csv")

    if st.button("Triage all", type="primary"):
        texts = []
        if file is not None:
            df = pd.read_csv(file)
            if "text" in df.columns:
                texts = df["text"].dropna().astype(str).tolist()
            else:
                st.error("Your CSV needs a column called 'text'.")
        else:
            texts = [t.strip() for t in pasted.splitlines() if t.strip()]

        if texts:
            texts = texts[:300]  # keep the demo fast
            res = pd.DataFrame(router.route(texts))[COLUMNS]
            human = int((res["decision"] != "Auto-routed").sum())

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tickets", len(res))
            m2.metric("Auto-routed", len(res) - human)
            m3.metric("Need human review", human)
            m4.metric("High urgency", int((res["urgency"] == "high").sum()))

            st.subheader("Tickets per team")
            st.bar_chart(res["team"].value_counts())
            st.dataframe(res, hide_index=True)
            st.download_button("Download results (CSV)", res.to_csv(index=False),
                               file_name="triaged_tickets.csv", mime="text/csv")

# ---------- Tab 3: model report ----------
with tab_report:
    final = json.loads((ROOT / "reports" / "final_results.json").read_text())
    bitext_base = json.loads((ROOT / "reports" / "baseline_metrics.json").read_text())
    bitext_bert = json.loads((ROOT / "reports" / "distilbert_metrics.json").read_text())

    st.markdown(f"""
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
""")
