import joblib

model = joblib.load("models/baseline.joblib")

messages = [
    "I was charged twice for my order",
    "where is my package",
    "i want to talk to a real person",
    "my parcel never showed up and i'm really annoyed",
    "how do I get my money back for a broken item",
]

for msg in messages:
    probs = model.predict_proba([msg])[0]   # probability for each of the 27 intents
    best = probs.argmax()                   # index of the most likely intent
    print(f"{msg!r:52} -> {model.classes_[best]:22} ({probs[best]:.0%})")