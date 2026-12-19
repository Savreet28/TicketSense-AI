import sys
import pandas as pd
from labels import INTENT_TO_TEAM

# Usage: python src/check_realworld.py [path]   (defaults to the test set)
path = sys.argv[1] if len(sys.argv) > 1 else "data/realworld/realworld_test.csv"
df = pd.read_csv(path)
train = pd.read_csv("data/processed/train.csv")

valid = set(INTENT_TO_TEAM) | {"out_of_scope"}

print("Checking:", path)
print("Total messages:", len(df))

bad = df[~df["intent"].isin(valid)]
if len(bad):
    print("\n❌ Unknown intent labels (fix spelling):")
    print(bad.to_string())

missing = valid - set(df["intent"])
print("\nIntents with no examples:", sorted(missing) if missing else "none ✅")

print("\nMessages per intent:")
print(df["intent"].value_counts().to_string())

norm = lambda s: s.str.lower().str.strip()
copied = set(norm(df["text"])) & set(norm(train["text"]))
print("\nCopied from training data:", len(copied), "✅" if not copied else "❌ rewrite these")
print("Duplicate messages in your set:", df["text"].duplicated().sum())

# The dev set must never share messages with the frozen test set
if "dev" in path:
    test = pd.read_csv("data/realworld/realworld_test.csv")
    leaked = set(norm(df["text"])) & set(norm(test["text"]))
    print("Overlap with real-world TEST set:", len(leaked), "✅" if not leaked else "❌ remove these")