# prepare_matched_from_csv
import os
import csv
import shutil

# Paths
csv_path = "Brats2020/name_mapping.csv"
brats20_dir = "Brats2020_matched"
brain_root = "brain_Dataset"
output_dir = "brain_Dataset_matched"

os.makedirs(output_dir, exist_ok=True)
matched = 0

with open(csv_path, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        brats20_id = row.get("BraTS_2020_subject_ID") or row.get("BraTS2020") or row.get("BraTS_ID")
        brats19_id = row.get("BraTS_2019_subject_ID") or row.get("TCGA_TCIA_subject_ID")

        if not brats20_id or not brats19_id:
            continue

        src = os.path.join(brain_root, brats19_id)
        dst = os.path.join(output_dir, brats20_id)

        if os.path.isdir(src) and all(os.path.isfile(os.path.join(src, f)) for f in ["ct.nii.gz", "mr.nii.gz", "mask.nii.gz"]) and os.path.isdir(os.path.join(brats20_dir, brats20_id)):
            shutil.copytree(src, dst, dirs_exist_ok=True)
            matched += 1
        else:
            print(f"❌ Skipping {brats20_id} → {brats19_id} (missing data)")

print(f"\n✅ Total valid matched cases copied: {matched}")
