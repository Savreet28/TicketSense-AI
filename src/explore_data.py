import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/bitext_tickets.csv")

print("=== Basic info ===")
print("Rows:", len(df))
print("Missing values per column:\n", df.isna().sum())

print("\n=== Examples per intent ===")
intent_counts = df["intent"].value_counts()
print(intent_counts)

print("\n=== Examples per category ===")
print(df["category"].value_counts())

lengths = df["instruction"].str.len()
print("\n=== Message length (characters) ===")
print(lengths.describe().round(1))

print("\n=== Duplicates ===")
print("Duplicate messages:", df.duplicated(subset="instruction").sum())

print("\n=== Placeholders like {{Order Number}} ===")
has_ph = df["instruction"].str.contains(r"\{\{", regex=True)
print(f"Messages with placeholders: {has_ph.sum()} ({has_ph.mean():.0%})")

# Save a bar chart of intent counts for the README later
plt.figure(figsize=(10, 7))
intent_counts.sort_values().plot(kind="barh")
plt.title("Number of examples per intent")
plt.xlabel("Count")
plt.tight_layout()
plt.savefig("reports/intent_distribution.png")
print("\nChart saved to reports/intent_distribution.png")