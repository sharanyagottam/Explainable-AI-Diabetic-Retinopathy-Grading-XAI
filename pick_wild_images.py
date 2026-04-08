import os
import random
import shutil
import pandas as pd

# =========================
# PATHS (CHANGE IF NEEDED)
# =========================
excel_path = r"C:\Users\shara\Downloads\Base31\Annotation Base31.xls"
image_folder = r"C:\Users\shara\Downloads\Base31"

output_folder = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\wild_images"
results_folder = r"C:\Users\shara\OneDrive\Documents\Desktop\DR_Project\wild_results"

# Create folders if not exist
os.makedirs(output_folder, exist_ok=True)
os.makedirs(results_folder, exist_ok=True)

# =========================
# READ EXCEL FILE
# =========================
df = pd.read_excel(excel_path)

# Rename columns properly (your excel has spaces)
df.columns = ["Image name", "Ophthalmologic department", "Retinopathy grade", "Risk of macular edema"]

# =========================
# FILTER ONLY VALID IMAGES
# =========================
df["full_path"] = df["Image name"].apply(lambda x: os.path.join(image_folder, str(x)))

df = df[df["full_path"].apply(os.path.exists)]

print("Total valid images found:", len(df))

# =========================
# SAMPLE SELECTION (15 images total)
# 4 classes exist: 0,1,2,3
# We'll pick balanced samples
# =========================
target_per_class = {
    0: 4,
    1: 4,
    2: 4,
    3: 3
}

selected_rows = []

for grade, count in target_per_class.items():
    grade_df = df[df["Retinopathy grade"] == grade]

    if len(grade_df) < count:
        print(f"⚠️ Not enough images for grade {grade}. Available: {len(grade_df)}")
        sample = grade_df
    else:
        sample = grade_df.sample(count, random_state=42)

    selected_rows.append(sample)

selected_df = pd.concat(selected_rows)

print("\nSelected images count:", len(selected_df))
print(selected_df[["Image name", "Retinopathy grade"]])

# =========================
# COPY FILES INTO wild_images/
# =========================
for _, row in selected_df.iterrows():
    src = row["full_path"]
    dst = os.path.join(output_folder, row["Image name"])

    shutil.copy(src, dst)

print("\n✅ 15 Wild images copied successfully into:", output_folder)

# =========================
# SAVE SELECTED LIST FOR REPORT
# =========================
csv_save_path = os.path.join(results_folder, "wild_selected_images.csv")
selected_df[["Image name", "Retinopathy grade"]].to_csv(csv_save_path, index=False)

print("✅ CSV saved at:", csv_save_path)
