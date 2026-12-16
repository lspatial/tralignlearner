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
from PIL import Image
import cv2
from torch.utils.data.dataloader import default_collate
import csv
from torch.utils import data


def ludataset(datapath,listFl):
    flist=[]
    with open(listFl, 'r') as f:
        tfls = f.readlines()
    for f in tfls:
        fl = f.replace("\n", "")
        flist.append(fl)
    datatset_ = traincls_dataset(datapath, flist)
    return datatset_ 

def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    return default_collate(batch)

class SegDataset(data.Dataset):
    """
    General segmentation dataset.
      image_ext == label_ext == ".npz"      : one file with keys 'img' and 'mask'
      image_ext="_sat.jpg", label_ext="_mask.png": separate image and label files
    """

    def __init__(self, srcpath, selist, image_ext=".npz", label_ext=".npz",
                 label_map=None, image_size=224, augment=False, transform=None,
                 add_channel=True, return_name=False, unknown_label=0):
        """
        selist       : CSV path from split_dset, or a list of image/label names
        label_map    : {class_index: (R, G, B)} for color masks, else None
        image_size   : output side length; None keeps the size
        add_channel  : mask as [1,H,W] (True) or [H,W] (False)
        return_name  : also return the sample name without suffix
        unknown_label: class for colors missing from label_map
        """
        super().__init__()
        self.srcpath = srcpath
        self.image_ext = image_ext if "." in image_ext else f".{image_ext}"
        self.label_ext = label_ext if "." in label_ext else f".{label_ext}"
        self.label_map = label_map
        self.image_size = image_size
        self.augment = augment
        self.transform = transform
        self.add_channel = add_channel
        self.return_name = return_name
        self.unknown_label = unknown_label
        if self.augment and self.transform is None:
            self.transform = self.default_transform()

        if isinstance(selist, (str, os.PathLike)):
            with open(selist, newline="", encoding="utf-8") as f:
                selist = [row["filename"] for row in csv.DictReader(f)]

        self.list = []  # (stem, image name, label name)
        for name in selist:
            stem = self._stem(name)
            img, lab = stem + self.image_ext, stem + self.label_ext
            if all(os.path.isfile(os.path.join(srcpath, p)) for p in (img, lab)):
                self.list.append((stem, img, lab))
        if not self.list:
            raise FileNotFoundError(f"No valid image/label pairs in {srcpath}")
        if len(self.list) < len(selist):
            print(f"Warning: skipped {len(selist) - len(self.list)} incomplete pairs")

    def _stem(self, name):
        # longest suffix first, so ".png" does not swallow "_mask.png"
        for ext in sorted((self.image_ext, self.label_ext), key=len, reverse=True):
            if name.endswith(ext):
                return name[:-len(ext)]
        raise ValueError(f"{name} matches neither {self.image_ext} nor {self.label_ext}")

    def default_transform(self):
        size = self.image_size or 224
        return A.Compose([
            A.RandomResizedCrop(size=(size, size)),
            A.HorizontalFlip(),
            A.RandomBrightnessContrast(p=0.2),
        ])

    @staticmethod
    def _read(path, key):
        if path.endswith(".npz"):
            with np.load(path, allow_pickle=True) as d:
                return d[key]
        if path.endswith(".npy"):
            return np.load(path)
        with Image.open(path) as im:
            #if key == "img" or im.mode == "P":
            im = im.convert("RGB")
            return np.array(im)

    def colormap_to_labelmap(self, mask):
        mask = mask[..., :3]
        colors = np.array(list(self.label_map.values()))
        if np.isin(colors, (0, 255)).all():  # pure colors: remove edge noise
            mask = np.where(mask > 127, 255, 0)
        out = np.full(mask.shape[:2], self.unknown_label, dtype=np.int32)
        for label, color in self.label_map.items():
            out[np.all(mask == np.array(color), axis=-1)] = label
        return out

    def __getitem__(self, index):
        stem, img_name, lab_name = self.list[index]
        try:
            # uint8, so that color augmentations work on the 0-255 range
            img = self._read(os.path.join(self.srcpath, img_name), "img")
            img = np.clip(img, 0, 255).astype(np.uint8)
            mask = self._read(os.path.join(self.srcpath, lab_name), "mask")

            if self.label_map is not None and mask.ndim == 3:
                mask = self.colormap_to_labelmap(mask)
            elif mask.ndim == 3:
                raise ValueError("Color mask found: please pass label_map")
            mask = mask.astype(np.int32)

            if self.augment:
                out = self.transform(image=img, mask=mask)
                img, mask = out["image"], out["mask"]

            s = self.image_size
            if s and img.shape[:2] != (s, s):
                img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)

            img = np.ascontiguousarray(np.moveaxis(img, -1, 0), dtype=np.float32) / 255.0
            mask = np.ascontiguousarray(mask, dtype=np.float32)
            if self.add_channel:
                mask = mask[None]

            return (img, mask, stem) if self.return_name else (img, mask)

        except Exception as e:
            print(f"Error loading {img_name} / {lab_name}: {e}")
            raise

    def __len__(self):
        return len(self.list)


class traincls_dataset(data.Dataset):
    def __init__(self, srcpath, selist=None,augment=True,transform=None):
        super(traincls_dataset, self).__init__()
        self.srcpath = srcpath
        self.list = [s for s in selist if os.path.exists(os.path.join(self.srcpath,s))]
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
        if not os.path.exists(f_path):
            return None    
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
