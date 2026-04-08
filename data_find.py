import os
import pandas as pd

BASE = "data"

splits = ["train_images", "test_images", "val_images"]

rows = []

print("\n========== DATA STRUCTURE ==========\n")

for split in splits:
    path = os.path.join(BASE, split)

    if not os.path.exists(path):
        print(f"❌ {split} NOT FOUND\n")
        continue

    print(f"\n---- {split.upper()} ----")

    for cls in sorted(os.listdir(path)):
        cls_path = os.path.join(path, cls)

        if not os.path.isdir(cls_path):
            continue

        files = os.listdir(cls_path)
        count = len(files)

        print(f"Class {cls} -> {count} images")

        # print 5 sample names
        print("Samples:", files[:5])

        # save to csv
        for f in files:
            rows.append({
                "split": split,
                "class": cls,
                "filename": f
            })

print("\nSaving full listing to file...")

df = pd.DataFrame(rows)
df.to_csv("dataset_listing.csv", index=False)

print("\n✅ Saved: dataset_listing.csv")
print("Send me this file or paste first 30 rows here.")
