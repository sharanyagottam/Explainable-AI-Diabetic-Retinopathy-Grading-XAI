import pandas as pd
from sklearn.utils import resample

CSV_PATH = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\dataset_listing.csv"

df = pd.read_csv(CSV_PATH)

# use only train split
df = df[df["split"]=="train_images"]

print("\nBefore balancing:")
print(df["class"].value_counts())

max_count = df["class"].value_counts().max()
balanced = []

for c in df["class"].unique():
    temp = df[df["class"]==c]

    if len(temp) < max_count:
        temp = resample(
            temp,
            replace=True,
            n_samples=max_count,
            random_state=42
        )

    balanced.append(temp)

balanced_df = pd.concat(balanced)

print("\nAfter balancing:")
print(balanced_df["class"].value_counts())

balanced_df.to_csv("balanced_data.csv", index=False)
print("\n✅ Saved: balanced_data.csv")
