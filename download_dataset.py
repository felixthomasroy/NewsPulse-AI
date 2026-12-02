import os
from datasets import load_dataset

os.makedirs("data", exist_ok=True)

print("Downloading dataset...")

dataset = load_dataset(
    "dnakhla/us-news-headlines-enriched"
)

split = list(dataset.keys())[0]

df = dataset[split].to_pandas()

df = df[[
    "headline",
    "description",
    "sentiment_label",
    "outlet"
]].copy()

df.to_csv("data/news_dataset.csv", index=False)

print("\nDataset downloaded successfully!")
print("Total records:", len(df))

print("\nSentiment distribution:")
print(df["sentiment_label"].value_counts())

print("\nSample records:")
print(df.head())