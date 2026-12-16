import shutil
import os
import kagglehub
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--output_dir", type=str, default="./data/DeepGlobe")
args = parser.parse_args()


cache_path = kagglehub.dataset_download("balraj98/deepglobe-land-cover-classification-dataset")
print("Default path:", cache_path)

target_dir = args.output_dir
os.makedirs(target_dir, exist_ok=True)

shutil.copytree(os.path.join(cache_path, "train"), os.path.join(target_dir, "train"), dirs_exist_ok=True)
shutil.copy(os.path.join(cache_path, "class_dict.csv"), os.path.join(target_dir, "class_dict.csv"))

print(f"All done: {os.path.abspath(target_dir)}")