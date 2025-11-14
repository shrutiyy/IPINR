# make_dummy_brain_dataset
import os
import shutil

brats_dir = "Brats2020"
brain_dir = "brain_Dataset"
os.makedirs(brain_dir, exist_ok=True)

print("🔍 Listing folders in Brats2020/")
all_folders = sorted(os.listdir(brats_dir))
for f in all_folders[:30]:
    print("  ", f)

# Filter for BraTS20_Training
candidates = [f for f in all_folders if f.startswith("BraTS20_Training")]
print(f"✅ Found {len(candidates)} candidates starting with BraTS20_Training")

# Copy first 100 (or fewer) into brain_Dataset
n = min(100, len(candidates))
used = 0
for i, name in enumerate(candidates):
    src = os.path.join(brats_dir, name)
    dst = os.path.join(brain_dir, f"BraTS20_Training_{i+1:03d}")
    if not os.path.exists(dst):
        shutil.copytree(src, dst)
        used += 1

print(f"✅ Copied {used} Brats2020 cases into brain_Dataset/")
