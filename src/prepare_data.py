import re
import pandas as pd
from sklearn.model_selection import train_test_split
from labels import get_team, get_urgency

df = pd.read_csv("data/raw/bitext_tickets.csv")

# Keep only what we need; rename "instruction" to the clearer name "text"
df = df[["instruction", "category", "intent", "flags"]].rename(columns={"instruction": "text"})


def mask_placeholders(text: str) -> str:
    # "{{Order Number}}" -> "[ORDER_NUMBER]"
    return re.sub(
        r"\{\{(.*?)\}\}",
        lambda m: "[" + m.group(1).strip().upper().replace(" ", "_") + "]",
        text,
    )


df["text"] = df["text"].apply(mask_placeholders).str.strip()

# Remove duplicates BEFORE splitting (prevents data leakage)
before = len(df)
df = df.drop_duplicates(subset="text")
print(f"Removed {before - len(df)} duplicate messages, {len(df)} left")

# Add rule-based labels
df["team"] = df["intent"].apply(get_team)
df["urgency"] = [get_urgency(t, i) for t, i in zip(df["text"], df["intent"])]

# 70% train, then split the remaining 30% in half: 15% val, 15% test
train_df, temp_df = train_test_split(
    df, test_size=0.30, stratify=df["intent"], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, stratify=temp_df["intent"], random_state=42
)

train_df.to_csv("data/processed/train.csv", index=False)
val_df.to_csv("data/processed/val.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")
print("\nTeams:\n", df["team"].value_counts())
print("\nUrgency:\n", df["urgency"].value_counts())