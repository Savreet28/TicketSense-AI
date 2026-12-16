import re


def clean_text(text: str) -> str:
    # Dataset-style placeholders: "{{Order Number}}" -> "[ORDER_NUMBER]"
    text = re.sub(
        r"\{\{(.*?)\}\}",
        lambda m: "[" + m.group(1).strip().upper().replace(" ", "_") + "]",
        text,
    )
    # Real-world numbers with 4+ digits (order/invoice IDs) -> "[ORDER_NUMBER]"
    text = re.sub(r"\b\d{4,}\b", "[ORDER_NUMBER]", text)
    return text.strip()