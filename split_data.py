import os, shutil
from sklearn.model_selection import train_test_split
from tqdm import tqdm

data_root = r"C:\Sign Language\asl_dataset"
output_root = r"C:\Sign Language\asl_dataset_split"

classes = os.listdir(data_root)

for cls in tqdm(classes, desc="Processing classes"):
    cls_dir = os.path.join(data_root, cls)
    if not os.path.isdir(cls_dir):
        continue

    images = os.listdir(cls_dir)
    train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)

    for split, split_imgs in [("train", train_imgs), ("val", val_imgs)]:
        split_dir = os.path.join(output_root, split, cls)
        os.makedirs(split_dir, exist_ok=True)

        for img in tqdm(split_imgs, desc=f"{cls} → {split}", leave=False):
            shutil.copy(
                os.path.join(cls_dir, img),
                os.path.join(split_dir, img)
            )
