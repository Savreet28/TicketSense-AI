import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
)

train_df = pd.read_csv("data/processed/train.csv")
val_df = pd.read_csv("data/processed/val.csv")

# Text -> TF-IDF numbers -> Logistic Regression classifier
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000)),
])

# Learn from the training set only
model.fit(train_df["text"], train_df["intent"])

# Evaluate on the validation set (data the model has never seen)
val_pred = model.predict(val_df["text"])
accuracy = accuracy_score(val_df["intent"], val_pred)
macro_f1 = f1_score(val_df["intent"], val_pred, average="macro")

print(f"Validation accuracy: {accuracy:.4f}")
print(f"Validation macro-F1: {macro_f1:.4f}\n")
print(classification_report(val_df["intent"], val_pred, digits=3))

# Confusion matrix image: which intents get mixed up?
fig, ax = plt.subplots(figsize=(14, 14))
ConfusionMatrixDisplay.from_predictions(
    val_df["intent"], val_pred, ax=ax, xticks_rotation=90, colorbar=False
)
ax.set_title("Baseline (TF-IDF + LogReg) - validation confusion matrix")
plt.tight_layout()
plt.savefig("reports/baseline_confusion_matrix.png")

# Save the trained model and its scores
joblib.dump(model, "models/baseline.joblib")
with open("reports/baseline_metrics.json", "w") as f:
    json.dump(
        {"model": "tfidf_logreg", "split": "validation",
         "accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4)},
        f, indent=2,
    )
print("Saved model to models/baseline.joblib and metrics to reports/")