from datasets import load_dataset

# Download the dataset from Hugging Face (cached after the first time)
dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")

# It comes as a DatasetDict with one split called "train" — convert to pandas
df = dataset["train"].to_pandas()

# Save an untouched copy to data/raw
df.to_csv("data/raw/bitext_tickets.csv", index=False)

print("Shape (rows, columns):", df.shape)
print("Columns:", list(df.columns))
print("Number of intents:", df["intent"].nunique())
print("\nSample row:")
print(df[["instruction", "category", "intent"]].iloc[0])