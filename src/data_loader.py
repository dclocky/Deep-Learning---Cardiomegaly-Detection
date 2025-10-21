import os
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from zipfile import ZipFile as ZipFile

BASE_DIR = r"C:\Users\emily\OneDrive\Desktop\Daryn\DL and PA\resized_224"
CATEGORIES = ["Cardiomegaly", "No Finding"]
random_seed = 42

fpath = f"{BASE_DIR}/train"
categories = os.listdir(fpath)
print("List of categories = ", categories)
print("No. of categories = ", len(categories))

data = r"C:\Users\emily\OneDrive\Desktop\Daryn\DL and PA\Dataset-20250702.zip"
with ZipFile(r"C:\Users\emily\OneDrive\Desktop\Daryn\DL and PA\Dataset-20250702.zip", 'r') as zip_object:
    zip_object.extractall()

with ZipFile(r"C:\Users\emily\AppData\Local\Temp\24e978e9-cdd6-4ee1-8686-1fe0c3c47aaf_Dataset-20250702.zip.aaf\resized_224.zip", 'r') as zip_object:
    zip_object.extractall()

def load_dataset(dataset_type):
    dataset_path = Path(BASE_DIR) / dataset_type
    images, labels = [], []

    for class_idx, class_name in enumerate(CATEGORIES):
        class_path = dataset_path / class_name
        if not class_path.exists():
            raise ValueError(f"Missing directory: {class_path}")

        for img_file in class_path.glob("*"):
            img = cv2.imread(str(img_file))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img).resize((224, 224))
                images.append(np.array(img))
                labels.append(class_idx)

    return np.array(images), np.array(labels)

x_train, y_train = load_dataset("train")
x_val, y_val = load_dataset("validation")
x_test, y_test = load_dataset("test")
