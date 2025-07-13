import os
import sys
import shutil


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
    data_root = "/adt_rsdata/meishan_data_2022/dongpo/samples_cdist0"
    keys = ["commercial", "cultivate", "'garden fields'", "industry",
            "public", "residential", "transport", "water", "woodlands"]
    if key_land not in keys:
        return None
    trainpath = data_root + "/" + key_land + "/scheme0/all"
    testpath = data_root + "/" + key_land + "/scheme0/all"
    trainfl = data_root + "/" + key_land + "/scheme0/model_swinunet_60t30v_random_180epoch/train_list.txt"
    testfl = data_root + "/" + key_land + "/scheme0/model_swinunet_60t30v_random_180epoch/validation_list.txt"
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
