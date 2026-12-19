# 🎫 TicketSense AI: Customer Support Ticket Triage

**Live demo:** https://ticketsense-triage.streamlit.app
**Model:** https://huggingface.co/savreet28/ticketsense-distilbert

Automatically sorts customer-support messages: **intent → team → urgency**. Tickets the model
is unsure about are sent to a human instead of being guessed.

![Single ticket](reports/screenshot_single.png)

## Results

| Model | Bitext benchmark | Realistic messages (150, hand-written) |
|---|---|---|
| TF-IDF + Logistic Regression | 99.2% | 57.0% |
| DistilBERT (fine-tuned) | 99.7% | **68.9%** |

**Key finding:** the benchmark is templated text, so every model scores about 99%. On realistic, messy messages
the baseline drops to 57%. Fine-tuning DistilBERT recovers 12 points.

**Human-in-the-loop routing** (confidence threshold 0.80, tuned on a separate dev set):

| | |
|---|---|
| Tickets auto-routed | 49% |
| Accuracy on auto-routed tickets | **87.9%** |
| Off-topic messages sent to a human | 93% |

## How it works

```
data (Bitext, 26.9k) → clean + dedupe + stratified split → TF-IDF baseline
   → fine-tune DistilBERT → evaluate on realistic messages → calibrate (label smoothing + temperature)
   → tune review threshold on dev set → router (team + urgency) → Streamlit app
```

- **Data:** [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), 27 intents.
  2,237 duplicates removed *before* splitting to avoid leakage.
- **Models:** TF-IDF (1–2 grams) + Logistic Regression baseline; DistilBERT fine-tuned with Hugging Face `Trainer`.
- **Calibration:** label smoothing (0.1) + temperature scaling (T = 1.1), so confidence scores are meaningful.
- **Evaluation:** a frozen 150-message test set and a separate 96-message dev set for tuning. The test set was used once.
- **Routing:** intent → team (5 teams) and urgency (rules + urgent keywords).

![Batch triage](reports/screenshot_batch.png)

## Run locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/download_data.py && python src/prepare_data.py
python src/train_baseline.py && python src/train_distilbert.py
python src/tune_threshold.py && python src/final_eval.py
streamlit run app/streamlit_app.py
```

To skip training, just run `streamlit run app/streamlit_app.py`. It downloads the trained model from the Hugging Face Hub.

## Project structure

| File | Purpose |
|---|---|
| `src/download_data.py`, `prepare_data.py`, `preprocess.py`, `labels.py` | Data pipeline + team/urgency rules |
| `src/train_baseline.py`, `train_distilbert.py` | Model training |
| `src/compare_realworld.py`, `tune_threshold.py`, `final_eval.py` | Evaluation, calibration, threshold |
| `src/predictors.py`, `router.py` | Inference + triage logic |
| `app/streamlit_app.py` | Streamlit demo (deployed on Streamlit Community Cloud) |

## Limitations

- Training data is synthetic (Bitext); team and urgency are rule-based, derived from the intent.
- The realistic test/dev messages were hand-written to mimic real tickets. They are not real customer data.
- English only, 27 fixed intents; an off-topic message can still be auto-routed if the model is confident.
