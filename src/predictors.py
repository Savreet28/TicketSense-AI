import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from preprocess import clean_text


class BaselinePredictor:
    name = "TF-IDF + LogReg"

    def __init__(self, path="models/baseline.joblib"):
        self.model = joblib.load(path)

    def predict(self, texts):
        probs = self.model.predict_proba([clean_text(t) for t in texts])
        intents = list(self.model.classes_[probs.argmax(axis=1)])
        return intents, probs.max(axis=1)


class DistilBertPredictor:
    name = "DistilBERT (fine-tuned)"

    def __init__(self, path="models/distilbert"):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.eval()   # switch off training-only behaviour (dropout)

    def predict(self, texts, temperature=1.0):
        enc = self.tokenizer(
            [clean_text(t) for t in texts],
            truncation=True, max_length=64, padding=True, return_tensors="pt",
        )
        with torch.no_grad():   # no learning here, so skip gradient tracking (faster)
            logits = self.model(**enc).logits / temperature   # temperature scaling (calibration)
            probs = torch.softmax(logits, dim=-1).numpy()
        intents = [self.model.config.id2label[i] for i in probs.argmax(axis=1)]
        return intents, probs.max(axis=1)