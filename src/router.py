import json
from predictors import DistilBertPredictor
from labels import get_team, get_urgency


class TicketRouter:
    """Full triage: intent -> team -> urgency -> auto-route or human review."""

    def __init__(self, model_path="models/distilbert", config_path="config/routing.json"):
        with open(config_path) as f:
            cfg = json.load(f)
        self.temperature = cfg["temperature"]
        self.threshold = cfg["threshold"]
        self.model = DistilBertPredictor(model_path)

    def route(self, texts):
        intents, confs = self.model.predict(texts, temperature=self.temperature)
        results = []
        for text, intent, conf in zip(texts, intents, confs):
            auto = bool(conf >= self.threshold)
            results.append({
                "text": text,
                "intent": intent,
                "team": get_team(intent),
                "urgency": get_urgency(text, intent),
                "confidence": round(float(conf), 3),
                "auto_routed": auto,
                "decision": "Auto-routed" if auto else "Needs human review",
            })
        return results


if __name__ == "__main__":
    router = TicketRouter()
    samples = [
        "I was charged twice for my order, fix this ASAP!!",
        "where is my package, it's been a week",
        "how do I change the address on my order 48213",
        "can you recommend a good pizza place nearby",
    ]
    for r in router.route(samples):
        print(f"{r['decision']:20} {r['confidence']:.0%}  {r['intent']:22} {r['team']:20} {r['urgency']:6}  | {r['text'][:40]}")