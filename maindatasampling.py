import sys
import os
import shutil
import pandas as pd  
from  data.patchsampling import parpatchSampling
import argparse
import random 
import numpy as np

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

def samplepatches(imgpath,labpath, imgexts,maskexts,clsmap, seed=1,border=0, tpath=None,multiclass=False,fprop=0.1,nprop=0.006,sprop=0.66):
    '''
    Sample image patches from source images and their corresponding labels.

    This function performs parallel patch sampling from a set of images and their
    corresponding label files. It creates a target directory for storing the sampled
    patches and uses a parallel sampling method to extract patches.

    Parameters:
    -----------
    imgpath (str): Path to the directory containing source images.
    labpath (str): Path to the directory containing label files corresponding to the images.
    border (int): Optional, border value used in patch sampling (default is 0).
                Controls the boundary conditions during patch extraction.
    tpath (str): optional Target path where sampled patches will be saved.
        If None, the function returns without doing anything.

    Returns:
    --------
    None
        The function saves sampled patches to the specified target path.

    Raises:
    -------
    OSError
        If there are issues creating or removing the target directory.
    '''
    if tpath is None:
        return
    if os.path.exists(tpath):
        shutil.rmtree(tpath)
    os.makedirs(tpath)
    set_seed(seed)
    sampling = parpatchSampling(imgpath,labpath, imgexts,maskexts,clsmap, patchsize = 224, border = border, ncore = 1,multicls=multiclass)
    if multiclass:
        sampling.sammulticlspatchBFl(tpath,fprop,nprop,sprop)
    else:
        sampling.samallpatchBFl(tpath,fprop,nprop,sprop)


def configArgs(parser=None):    
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument('--data_name', type=str,
                            default='deepglobe', help='Dataset name for sampling patches (default: DeepGlobe)')
    parser.add_argument('--img_src', type=str,
                        default='/sde/deepglobe_land_cover/train', help='Root directory for the image dataset')
    parser.add_argument('--label_src', type=str,
                        default='/sde/deepglobe_land_cover/train', help='Root directory for the label dataset')
    parser.add_argument('--img_exts',nargs="+",  type=str, default=['_sat.jpg'],
                        help='Image file extensions to consider for sampling')
    parser.add_argument('--mask_exts',nargs="+",  type=str, default=['_mask.png'],
                        help='Mask file extensions to consider for sampling')    
    parser.add_argument('--seed', type=int,
                        default=1, help='Seed for sampling')
    parser.add_argument( "--clsmap_file", type=str, default=None,
                         help="File containing the class mapping RGB values",)
    parser.add_argument('--border', type=int,
                        default=0, help='Border size for patch sampling, default: 0')
    parser.add_argument('--multicls', action='store_true',
                        help='Multiclass classification flag: default: False')
    parser.add_argument('--fprop', type=float, default=0.1, 
                        help='Probability of skipping a full positive instance (default is 0.1)')
    parser.add_argument('--nprop', type=float,
                        default=0.006, help='Probability of including a full negative instance (default is 0.006)')
    parser.add_argument('--sprop', type=float, default=0.66, 
                        help='Proportion of samples to be used for training (default is 0.66)')
    parser.add_argument('--output_root', type=str, default='/sde', 
                            help='Root directory for saving the sampled patches')
    return parser 


def main():
    '''
    Main function to retrieve training and testing patches from original images and labels.

    This script is designed to extract image patches for further processing or analysis.
    It uses a fixed source image and label directory, with a configurable border value
    and a predefined target path for sampled patches.

    The main steps are:
    1. Define source image and label directories
    2. Set border value for patch sampling
    3. Generate a target path based on the border value
    4. Call parallel samplepatches() to extract and save patches
    '''
    args = configArgs().parse_args()
    tf='/sde/deepglobe_land_cover/class_dict.csv'
    clsmap=pd.read_csv(args.clsmap_file if args.clsmap_file is not None else tf)
    clsmap["key"] = range(1, len(clsmap) + 1)
    clsmap.loc[clsmap.index[-1], "key"] = 0
    tpath = args.output_root + '/'+ args.data_name +'/samples_border_' + str(args.border) + ('_mclass' if args.multicls else '')
    samplepatches(args.img_src, args.label_src, args.img_exts, args.mask_exts,
                  clsmap, args.seed, args.border, tpath, args.multicls,args.fprop, args.nprop, args.sprop)

if __name__ == '__main__':
    main()