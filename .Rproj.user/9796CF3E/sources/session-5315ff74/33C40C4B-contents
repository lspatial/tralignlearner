import os
import random
import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
import torch.utils.data as data
import albumentations as A
from PIL import Image as im
import cv2

def ludataset(datapath,listFl):
    flist=[]
    with open(listFl, 'r') as f:
        tfls = f.readlines()
    for f in tfls:
        fl = f.replace("\n", "")
        flist.append(fl)
    datatset_ = traincls_dataset(datapath, flist)
    return datatset_ 


class traincls_dataset(data.Dataset):
    def __init__(self, srcpath, selist=None,augment=True,transform=None):
        super(traincls_dataset, self).__init__()
        self.list = selist
        self.srcpath = srcpath
        self.augment = augment
        self.transform = transform
        if self.augment and self.transform is None:
            self.transform=self.default_transform()

    def default_transform(self):
        transform = A.Compose([
            A.RandomResizedCrop(width=224, height=224),  # Resize and crop to 224x224
            A.HorizontalFlip(),  # Random horizontal flip
            A.RandomBrightnessContrast(p=0.2),  # Random brightness/contrast adjustment
            # Image normalization
        ])
        return transform

    def __getitem__(self, index):
        f_path = os.path.join(self.srcpath, self.list[index])
        assert os.path.exists(f_path), f"File not found: {f_path}"
        try:
            adata = np.load(f_path, allow_pickle=True)
            img = adata['img'].astype(np.float32)
            mask = adata['mask']

            if self.augment:
                augmented = self.transform(image=img, mask=mask)
                img = augmented['image']
                mask = augmented['mask']

            # Normalize image (assuming pixel values are 0-255)
            img = img / 255.0

            # Move channel dimension and ensure float32
            img = np.moveaxis(img, -1, 0).astype(np.float32)

            # Ensure mask is 2D with added channel dimension
            mask = mask[None, :, :].astype(np.float32)

            return img, mask

        except Exception as e:
            print(f"Error loading {f_path}: {e}")
            raise

    def __len__(self):
        return len(self.list)


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k) # 沿指定轴旋转90度，进行k次
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy() # 将数组的axis维度的index进行颠倒
    label = np.flip(label, axis=axis).copy()
    return image, label

def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False) # 旋转
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label

class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0) # 缩放
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0) # 0表示在张量最外层加一个中括号变成第一维
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        self.sample_list = open(os.path.join(list_dir, self.split+'.txt')).readlines()
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split == "train":
            slice_name = self.sample_list[idx].strip('\n')
            data_path = os.path.join(self.data_dir, slice_name+'.npz')
            data = np.load(data_path)
            image, label = data['image'], data['label']
        else:
            vol_name = self.sample_list[idx].strip('\n')
            filepath = self.data_dir + "/{}.npy.h5".format(vol_name)
            data = h5py.File(filepath)
            image, label = data['image'][:], data['label'][:]

        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample
