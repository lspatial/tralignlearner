from data.dataset import traincls_dataset,SegDataset
import time
import csv 
from collections import OrderedDict

def saveargs(args,targetpath):
    """
    Save the configuration arguments to a text file for experiment tracking.

    Args:
        args (argparse.Namespace): Parsed command-line arguments
        targetpath (str): Directory path to save the arguments file
    """
    args_dict = vars(args)
    tarfl=targetpath+'/args_config.txt'
    with open(tarfl, "w") as txt_file:
       for key, value in args_dict.items():
          txt_file.write(f"{key}: {value}\n")

def _read_filenames_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [row["filename"] for row in csv.DictReader(f)]

def load_color_map(csv_path):
    color_map = OrderedDict()
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            color_map[row["name"].strip()] = (int(row["r"]), int(row["g"]), int(row["b"]))
    return color_map

def loadData(train_path,test_path,trainlist_fl,testlist_fl,image_ext, label_ext, image_size,
             label_map_fl=None,isagument=True,unknown_label=0):
    """
         Load training and testing datasets from specified paths and file lists.

        Args:
            train_path (str): Path to training data directory
            test_path (str): Path to testing data directory
            trainlist_fl (str): Path to training file list
            testlist_fl (str): Path to testing file list

        Returns:
            tuple: Training and testing datasets
        """
    val = []
    tra = []
    val = _read_filenames_csv(testlist_fl)
    tra = _read_filenames_csv(trainlist_fl)
    print(f'train_path:{train_path}')
    if label_map_fl is not None: 
        color_map = load_color_map(label_map_fl)                 # {name: (r, g, b)}
        label_map = {i: rgb for i, rgb in enumerate(color_map.values())}   # {index: (r, g, b)}
        print("color_map:", color_map) 
        print("label_map:", label_map)
    train_datatset_ = SegDataset(train_path, tra, image_ext=image_ext, label_ext=label_ext,
                 label_map=label_map, image_size=image_size,augment=isagument,unknown_label=unknown_label)
    test_datatset_ = SegDataset(test_path, val,image_ext=image_ext, label_ext=label_ext,
                 label_map=label_map, image_size=image_size,augment=False,unknown_label=unknown_label)
    print("The length of train set is: {}".format(len(train_datatset_)))
    print("The length of test set is: {}".format(len(test_datatset_)))
    return train_datatset_, test_datatset_

def loadData_origin(train_path,test_path,trainlist_fl,testlist_fl,isagument=True):
    """
         Load training and testing datasets from specified paths and file lists.

        Args:
            train_path (str): Path to training data directory
            test_path (str): Path to testing data directory
            trainlist_fl (str): Path to training file list
            testlist_fl (str): Path to testing file list

        Returns:
            tuple: Training and testing datasets
        """
    val = []
    tra = []
    with open(testlist_fl, 'r') as f:
        valid = f.readlines()
    for v in valid:
        v_list = v.replace("\n", "")
        val.append(v_list)
    print('val', len(val))

    with open(trainlist_fl, 'r') as f:
        train_ = f.readlines()
    for tr in train_:
        train_list = tr.replace("\n", "")
        tra.append(train_list)
    print('tra', len(tra))
    print(f'train_path:{train_path}')
    train_datatset_ = SegDataset(train_path, tra,augment=isagument)
    test_datatset_ = SegDataset(test_path, val,augment=False)
    print("The length of train set is: {}".format(len(train_datatset_)))
    print("The length of test set is: {}".format(len(test_datatset_)))
    return train_datatset_, test_datatset_

def calTime(start_time):
    """
        Calculate and print the total runtime of the training process.
        Args:
            start_time (float): Start time of the training process
    """
    end_time = time.time()
    run_time = round(end_time - start_time)
    whole_hour = run_time // 3600
    whole_minute = (run_time - 3600 * whole_hour) // 60
    whole_second = run_time - 3600 * whole_hour - 60 * whole_minute
    print(f'running time：{whole_hour}, hour; {whole_minute}, minute, {whole_second} second')
    return