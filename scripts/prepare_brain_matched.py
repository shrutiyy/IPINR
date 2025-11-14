#!/usr/bin/env python3
# prepare_brain_matched
import os, csv, shutil, sys

mapping_csv = sys.argv[1] if len(sys.argv)>1 else "Brats2020/name_mapping.csv"
brain_in = "brain_Dataset"
brain_out = "brain_Dataset_matched"
os.makedirs(brain_out, exist_ok=True)

count = 0
with open(mapping_csv) as f:
    reader = csv.DictReader(f)
    for row in reader:
        br20 = row["BraTS_2020_subject_ID"]
        br19 = row["BraTS_2019_subject_ID"]
        src = os.path.join(brain_in, br20)
        if row["BraTS_2020_subject_ID"]=="NA":
            continue
        if os.path.isdir(src) and \
           os.path.isfile(os.path.join(src, "ct.nii.gz")) and \
           os.path.isfile(os.path.join(src, "mr.nii.gz")):
            dst = os.path.join(brain_out, br20)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            count += 1
print(f"✅ Total valid matched cases copied: {count}")
