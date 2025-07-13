import sys
import os
import shutil
from  data.patchsampling import parpatchSampling

def samplepatches(imgpath,labpath, border=0, tpath=None):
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
    imgpath='/adt_desk/imgs'
    labpath='/adt_desk/labels'
    sampling = parpatchSampling(imgpath,labpath,patchsize = 224, border = border, ncore = 1)
    sampling.samallpatchBFl(tpath)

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
    sourceimg='/adt_desk/imgs'
    labelsimg='/adt_desk/labels'
    border = 0
    tpath = '/adt_rsdata/meishan_data_2023/samples_border_' + str(border)
    samplepatches(sourceimg,labelsimg,border, tpath)

if __name__ == '__main__':
    main()