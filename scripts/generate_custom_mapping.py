# generate_custom_mapping.py
import os
import csv

brats20_dir = "Brats2020_matched"
brats19_dir = "brain_Dataset"

brats20_ids = set(os.listdir(brats20_dir))
brats19_ids = set(os.listdir(brats19_dir))

matched_ids = sorted(brats20_ids & brats19_ids)

print(f"✅ Found {len(matched_ids)} valid matched subjects")

with open("custom_mapping.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["BraTS2020", "BraTS19"])
    for id_ in matched_ids:
        writer.writerow([id_, id_])
