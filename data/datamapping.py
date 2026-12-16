import os
import shutil
import random
import csv
from pathlib import Path
from typing import List

def land2folder(key_land):
    """
    Returns the specific file paths for training and testing data based on the provided land-use class.

    This function constructs paths to training and testing datasets for different land-use classes.
    If you are moving to another machine, please update the paths according to your environment.

    Args:
        key_land (str): The land-use class for which to fetch paths. Choose one from the following predefined list:
        "commercial", "cultivate", "garden fields", "industry", "public", "residential",
        "transport", "water", "woodlands".

    Returns:
        tuple: A tuple containing the following paths:
            - trainpath (str): Path to the training data.
            - testpath (str): Path to the testing data.
            - trainfl (str): Path to the training list file.
            - testfl (str): Path to the testing list file.
        If the provided land-use class is invalid, returns `None`.

    """
    data_root = "/sdb/transfer_data/"
    keys = ["commercial", "cultivate", "'garden fields'", "industry",
            "public", "residential", "transport", "water", "woodlands"]
    if key_land == "'garden fields'" or key_land == "garden_fields":
        key_land = "garden fields"
    elif key_land not in keys:
        return None
    trainpath = data_root + "/" + key_land + "/scheme0/all"
    testpath = data_root + "/" + key_land + "/scheme0/all"
    trainfl = data_root + "/" + key_land + "/scheme0/model_swinunet_60t30v_random_180epoch/train_list.txt"
    testfl = data_root + "/" + key_land + "/scheme0/model_swinunet_60t30v_random_180epoch/validation_list.txt"
    return trainpath, testpath, trainfl, testfl

def dpland2split(data_root,target_land,flagext='.tif',trainprop=0.8):
    majorfls=[] 
    for filename in os.listdir(data_root):
        if filename.endswith('.png'):
            majorfls.append(filename)
    trainpath = datapath
    testpath = datapath
    trainfl="/deva/dataset_RS/DeepGlobe/source/trainm.txt"
    testfl="/deva/dataset_RS/DeepGlobe/source/testm.txt" 
    
    if not os.path.exists(trainfl) or not os.path.exists(testfl):
      trainfls = sample(majorfls,int(len(majorfls)*trainprop))
      testfls = [x for x in majorfls if x not in trainfls] 

      with open(trainfl, "w") as file:
          file.writelines(item + '\n' for item in trainfls) 
    
      with open(testfl, "w") as file:
          file.writelines(item + '\n' for item in testfls)  
    return trainpath, testpath, trainfl, testfl 



def deftargetdirs(output_root, duty_flag):
    """
     Creates and returns the paths for the target directory, snapshot directory, and model directory.

    This function generates the necessary directories to store outputs, snapshots, and models.
    If the target directory already exists, it is deleted and recreated to ensure a clean state.

    Args:
        output_root (str): The root directory where the output will be stored.
        duty_flag (str): A unique flag used to create a specific subdirectory under the root for this output.

    Returns:
        tuple: A tuple containing the following paths:
            - targetpath (str): The root directory for the specific output, created from `output_root` and `duty_flag`.
            - snapshot_path (str): The path to store snapshot files, created within the target directory.
            - model_path (str): The path to store model files, created within the target directory.


    Returns:

    """
    targetpath = output_root + "/" + duty_flag
    if os.path.exists(targetpath):
        shutil.rmtree(targetpath)
    os.makedirs(targetpath)
    snapshot_path = targetpath + "/snapshot"
    os.makedirs(snapshot_path)
    model_path = targetpath + '/model'
    os.makedirs(model_path)
    return targetpath, snapshot_path, model_path

def _read_filenames_csv(csv_path: Path) -> List[str]:
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and "filename" in reader.fieldnames:
            return [
                Path((row.get("filename") or "").strip()).name
                for row in reader
                if (row.get("filename") or "").strip()
            ]

    # Fallback if a CSV has no header row
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = [row[0].strip() for row in reader if row and row[0].strip()]
        if rows and rows[0].lower() == "filename":
            rows = rows[1:]
        return [Path(item).name for item in rows]

def _read_filenames_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [row["filename"] for row in csv.DictReader(f)]


def _write_filenames_csv(path, names):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename"])
        writer.writerows([n] for n in names)

def split_dset(data_root, train_ratio=0.66, seed=1, recursive=False,
               image_ext=".npz", label_ext=".npz"):
    """
    Randomly split all *{image_ext} files in data_root into train/test.

    train.csv: image names (*{image_ext})
    test.csv : label names (image_ext replaced with label_ext)
    If image_ext == label_ext (e.g. ".npz"), names are unchanged.
    Existing train.csv and test.csv are kept as they are.

    Returns: (train_csv_path, test_csv_path)
    """
    root = Path(data_root)
    train_csv, test_csv = root / "train.csv", root / "test.csv"

    if train_csv.is_file() and test_csv.is_file():
        print(f"Existing CSVs in {root}; skipping split. "
              f"train {len(_read_filenames_csv(train_csv))}, "
              f"test {len(_read_filenames_csv(test_csv))}")
        return train_csv, test_csv

    def to_label(name):
        return name[:-len(image_ext)] + label_ext

    pattern = f"*{image_ext}"
    paths = root.rglob(pattern) if recursive else root.glob(pattern)
    # relative paths, so files in subfolders can still be found
    files = sorted(p.relative_to(root).as_posix() for p in paths)

    # e.g. image_ext=".png", label_ext="_mask.png": exclude labels from images
    if image_ext != label_ext and label_ext.endswith(image_ext):
        files = [f for f in files if not f.endswith(label_ext)]

    if not files:
        raise FileNotFoundError(f"No *{image_ext} files found in {root}")

    missing = [to_label(f) for f in files if not (root / to_label(f)).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} labels missing, e.g. {missing[:3]}")

    random.Random(seed).shuffle(files)

    n_train = int(round(len(files) * train_ratio))
    n_train = min(max(n_train, 1), len(files) - 1) if len(files) > 1 else len(files)
    train_files = files[:n_train]
    test_files = [to_label(f) for f in files[n_train:]]  # no-op if exts are equal

    _write_filenames_csv(train_csv, train_files)
    _write_filenames_csv(test_csv, test_files)

    print(f"Total {len(files)}: train {len(train_files)}, test {len(test_files)}")
    return train_csv, test_csv

