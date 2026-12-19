import json
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer,
)

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "models/distilbert"

train_df = pd.read_csv("data/processed/train.csv")
val_df = pd.read_csv("data/processed/val.csv")
test_df = pd.read_csv("data/processed/test.csv")

# Models work with numbers, so give each intent an ID: cancel_order -> 0, ...
labels = sorted(train_df["intent"].unique())
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for label, i in label2id.items()}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def to_dataset(df):
    # pandas table -> Hugging Face Dataset with "text" and numeric "label"
    ds = Dataset.from_pandas(pd.DataFrame({
        "text": df["text"].tolist(),
        "label": df["intent"].map(label2id).tolist(),
    }))
    # Turn every message into token IDs (cut off at 64 tokens)
    return ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=64),
        batched=True,
    )


train_ds = to_dataset(train_df)
val_ds = to_dataset(val_df)
test_ds = to_dataset(test_df)
print(train_ds)

# Pretrained DistilBERT + a new 27-class classification head
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(labels), id2label=id2label, label2id=label2id
)


def compute_metrics(eval_pred):
    logits, true_ids = eval_pred
    pred_ids = np.argmax(logits, axis=-1)   # highest score = predicted intent
    return {
        "accuracy": accuracy_score(true_ids, pred_ids),
        "macro_f1": f1_score(true_ids, pred_ids, average="macro"),
    }


args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=3,
    learning_rate=5e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    weight_decay=0.01,       
    label_smoothing_factor=0.1,      # train toward 90% confidence, not 100%        # mild regularisation against overfitting
    eval_strategy="epoch",           # check validation score after each epoch
    save_strategy="epoch",
    load_best_model_at_end=True,     # keep the epoch with the best val macro-F1
    metric_for_best_model="macro_f1",
    save_total_limit=1,
    seed=42,
    report_to="none",                # no external logging services
    dataloader_pin_memory=False,     # avoids a harmless warning on Mac GPUs
    logging_steps=100,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),  # pads each batch to equal length
    compute_metrics=compute_metrics,
)

trainer.train()

val_metrics = trainer.evaluate(val_ds)
test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
print("Validation:", val_metrics)
print("Test:", test_metrics)

# Saves model weights + tokenizer + label names together
trainer.save_model(OUTPUT_DIR)

with open("reports/distilbert_metrics.json", "w") as f:
    json.dump({
        "model": "distilbert-base-uncased (fine-tuned)",
        "val_accuracy": round(val_metrics["eval_accuracy"], 4),
        "val_macro_f1": round(val_metrics["eval_macro_f1"], 4),
        "test_accuracy": round(test_metrics["test_accuracy"], 4),
        "test_macro_f1": round(test_metrics["test_macro_f1"], 4),
    }, f, indent=2)
print(f"Saved model to {OUTPUT_DIR}")