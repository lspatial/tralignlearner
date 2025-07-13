from data.dataset import traincls_dataset
import time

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


def loadData(train_path,test_path,trainlist_fl,testlist_fl):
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
    train_datatset_ = traincls_dataset(train_path, tra)
    test_datatset_ = traincls_dataset(test_path, val)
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