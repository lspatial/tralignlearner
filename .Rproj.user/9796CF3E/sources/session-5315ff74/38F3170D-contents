import numpy as np
import torch

def fast_hist(a, b, n):
    """
    Return a histogram that's the confusion matrix of a and b
    :param a: np.ndarray with shape (HxW,)
    :param b: np.ndarray with shape (HxW,)
    :param n: num of classes
    :return: np.ndarray with shape (n, n)
    """
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)


def per_class_iu(hist):
    """
    Calculate the IoU(Intersection over Union) for each class
    :param hist: np.ndarray with shape (n, n)
    :return: np.ndarray with shape (n,)
    """
    np.seterr(divide="ignore", invalid="ignore")
    res = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist))
    np.seterr(divide="warn", invalid="warn")
    res[np.isnan(res)] = 0.
    return res


class ComputeIoU(object):
    """
 A class to compute the Intersection over Union (IoU) for each class, as well as the mean IoU
    across all classes.

    This class evaluates classification performance by tracking a confusion matrix and calculating
    the IoU for each class using true positive, false positive, and false negative values. It also
    computes the mean IoU, which is the average of the individual class IoUs, while providing flexibility
    to ignore certain classes when calculating the mean.

    Attributes:
        nclass (int): The number of classes in the dataset, used to define the size of the confusion matrix.
        cfsmatrix (np.ndarray): A confusion matrix that stores the counts of predicted vs. actual class labels.
        ious (dict): A dictionary to store the IoU values for each class (indexed by class label).

    """

    def __init__(self,nclass):
        """
         Initializes the ComputeIoU class with a specified number of classes.

        Args:
            nclass (int): The number of classes, which determines the size of the confusion matrix.      """
        self.nclass = nclass
        self.cfsmatrix = np.zeros((self.nclass, self.nclass), dtype="uint64")  # confusion matrix
        self.ious = dict()

    def get_cfsmatrix(self):
        """
        Returns the current confusion matrix.

        The confusion matrix tracks the relationship between predicted and actual class labels
        during the evaluation of the model.

        Returns:
            np.ndarray: The confusion matrix of shape (nclass, nclass).
        """
        return self.cfsmatrix

    def get_ious(self):
        """
         Computes and returns the IoU for each class based on the confusion matrix.

        The IoU for each class is calculated using the true positives, false positives, and false negatives.

        Returns:
            dict: A dictionary where the key is the class index, and the value is the IoU for that class.
        """
        self.ious = dict(zip(range(self.nclass), per_class_iu(self.cfsmatrix)))  # {0: iou, 1: iou, ...}
        return self.ious

    def get_miou(self, ignore=None):
        """
        Computes the mean IoU, optionally ignoring certain classes.
        Args:
            ignore (list or int, optional): Specifies classes to be ignored in the mean IoU calculation.
                                             If None, no classes are ignored.
        Returns:
            float: The mean IoU across all classes, excluding any specified in `ignore`.
        """
        self.get_ious()
        total_iou = 0
        count = 0
        for key, value in self.ious.items():
            if isinstance(ignore, list) and key in ignore or \
                    isinstance(ignore, int) and key == ignore:
                continue
            total_iou += value
            count += 1
        return total_iou / count

    def __call__(self, pred, label):
        """
         Updates the confusion matrix based on the predicted and true labels.

        Args:
            pred (numpy.ndarray or torch.Tensor): The predicted class labels, shape [N, H, W].
            label (numpy.ndarray or torch.Tensor): The true class labels, shape [N, H, W].

        The method assumes that both `pred` and `label` are of shape [N, H, W], where N is the batch size,
        and H, W are the height and width of the image. This function reshapes the arrays and updates the
        confusion matrix.
        """
        if torch.is_tensor(pred):
            pred = pred.numpy()
        if torch.is_tensor(label):
            label = label.numpy()
        assert pred.shape == label.shape

        self.cfsmatrix += fast_hist(pred.reshape(-1), label.reshape(-1), self.nclass).astype("uint64")

#######Examples:
'''
compute_iou = ComputeIoU(2) 
label=np.array([[1,0,1],[0,0,1]])
pred=np.array([[0,0,1],[0,0,0]])
compute_iou(pred, label)
compute_iou.get_ious()
miou = compute_iou.get_miou(ignore=0)
miou      
'''
