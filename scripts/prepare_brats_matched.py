#!/usr/bin/env python3
# prepare_brats_matched
import os, csv, shutil, sys

# Allow calling with or without an explicit CSV path:
mapping_csv = sys.argv[1] if len(sys.argv)>1 else "Brats2020/name_mapping.csv"
outdir = "Brats2020_matched"
os.makedirs(outdir, exist_ok=True)

with open(mapping_csv) as f:
    reader = csv.DictReader(f)
    for row in reader:
        br20 = row["BraTS_2020_subject_ID"]
        br19 = row["BraTS_2019_subject_ID"]
        if br20 == "NA" or not os.path.isdir(f"Brats2020/{br20}"):
            continue
        src = f"Brats2020/{br20}"
        dst = os.path.join(outdir, br20)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
print(f"✅ Matched and copied {len(os.listdir(outdir))} folders into {outdir}/")
