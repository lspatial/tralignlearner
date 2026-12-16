#from osgeo import gdal
import rasterio
import re
from rasterio.enums import Resampling
from multiprocessing import Process
import multiprocessing
from numpy import random
import sys
import os
import pandas as pd
import numpy as np
import gc
import shutil
import math

sys.path.append('..')

def _stem(fn, exts):
    """Strip the matching suffix (e.g. '_sat.jpg') to get the shared base name."""
    for ext in exts:
        if fn.endswith(ext):
            return fn[:-len(ext)]
    return None

from PIL import Image

def is_readable(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False

class parpatchSampling:
    """
    A parallel patch sampling class for extracting patches from large images.

    This class is designed to efficiently sample image patches from large raster images
    using parallel processing. It supports semantic segmentation and land use classification
    tasks by extracting patches with configurable sizes and borders.

    Attributes:
    -----------
    imgpath (str): Path to the directory containing source images
    labpath (str): Path to the directory containing corresponding label images
    ncore (it):  Number of CPU cores to use for parallel processing
    patchsize (int):  Size of the image patches to be extracted
    border (int):  Additional border size around the extracted patches
    imgids (list): List of image filenames to be processed
    clsmapDf (pd.DataFrame): DataFrame containing class mapping information for semantic segmentation
    """
    def __init__(self, imgpath,labpath, imgexts=['tif'], maskexts=None,clsmap=None, patchsize=256, border=0, ncore=1,multicls=False):
        """
         Initialize the parallel sampling object for image patch extraction.

        Parameters:
        -----------
        imgpath (str):  Path to the directory containing source images (expected to be .tif files)
        labpath (str):  Path to the directory containing corresponding label images
        patchsize (int): Optional, size of the image patches to be extracted (default is 256)
        border (int):, Optional, border size around the extracted patches (default is 0)
        ncore : int, optional, number of CPU cores to use for parallel processing (default is 1)
        clsmap (dict): Optional, dictionary containing class mapping information for semantic segmentation

        Attributes:
        ----------
        imgids (list): List of image filenames (with .tif extension) in the source directory
        clsmapDf (pandas.DataFrame), containing class mapping information for semantic segmentation

        """
        self.imgpath = imgpath
        self.labpath = labpath
        self.ncore = ncore
        self.patchsize = patchsize
        self.border = border
        self.imgexts = imgexts
        if imgexts is None:
            print('Please give image extension at least!')
            exit(1)
        elif maskexts is None:
            file_names = [fn for fn in os.listdir(self.imgpath)
                      if any(fn.endswith(ext) for ext in imgexts)]
            self.imgids = file_names
            self.imgroot = [re.sub(ext, '', fn) for fn in file_names
                            if fn.endswith(ext) for ext in imgexts]
        else:
            img_map = {}
            for fn in os.listdir(self.imgpath):
                s = _stem(fn, imgexts)
                if s is not None:
                    img_map[s] = fn
            mask_map = {}
            for fn in os.listdir(self.labpath):        # use self.maskpath if masks are in another folder
                s = _stem(fn, maskexts)
                if s is not None:
                    mask_map[s] = fn

            common = sorted(set(img_map) & set(mask_map))
            self.imgroot=common
            self.imgids = [img_map[s] for s in common]
            self.maskids = [mask_map[s] for s in common]
        if clsmap is None:
            clsmap = {'r': [128, 0,0,50, 0, 150, 0, 250, 150],
                       'g': [128, 50,100,50, 200, 150, 50, 200, 150],
                       'b': [128, 0,200,250, 150, 150, 50, 0, 0],
                       'name': ['background', 'public','commercial', 'water', 'transport', 'residential',
                       'woodlands', 'garden fields', 'cultivate'],
                       'key': [0, 1, 2, 3, 4, 5, 6,7,8]}
            self.clsmapDf = pd.DataFrame(clsmap)
        elif isinstance(clsmap, dict):
            self.clsmapDf = pd.DataFrame(clsmap)
        elif isinstance(clsmap,pd.DataFrame):
            self.clsmapDf = clsmap 
        elif isinstance(clsmap, int):
            self.clsmapDf = clsmap 
        else:
            self.clsmapDf = 0  
        print('self.imgids:', len(self.imgids))
        self.multicls=multicls

    def isPositiveInstance(self, multout, amask, tsize, ifm, it, jfm, jt, border_size=0):
        """
        Determine if a patch is a positive instance based on its mask.

        This method checks whether a specific image patch contains significant
        non-zero values, accounting for image boundaries and optional border sizes.

        Parameters:
        -----------
        multout (bool): Flag indicating whether the mask is multi-channel (True) or single-channel (False)
        amask (np.ndarray): Input mask array to be checked
        tsize (tuple): Total image size (rows, columns)
        ifm (int): Starting row index for the patch
        it (int): Ending row index for the patch
        jfm (int): Starting column index for the patch
        jt (int): Ending column index for the patch
        border_size (int), optional, additional border size around the patch (default is 0)

        Returns:  bool
        True if the patch contains non-zero values, False otherwise
        """
        tsize_r, tsize_c = tsize
        if it > tsize_r:
            it = tsize_r
            ifm = tsize_r - (it - ifm)
        if jt > tsize_c:
            jt = tsize_c
            jfm = tsize_c - (jt - jfm)
        if multout:
            ysam = amask[ifm:(it + border_size * 2), jfm:(jt + border_size * 2), :]
        else:
            ysam = amask[ifm:(it + border_size * 2), jfm:(jt + border_size * 2)]
        if self.multicls:
            ispositive = np.sum(ysam>0) > 0
        else:
            ispositive = np.sum(ysam) > 0
        return ispositive

    def val2MissVal(self, inarr, nsam, nodata=256, threshld=0.01):
        """
        Evaluate whether an input array contains an excessive amount of missing or no-data values.

        This method performs multiple checks to determine if an array has too many
        invalid or missing data points, which could indicate poor data quality.

        Parameters:
        -----------
        inarr (np.ndarray): Input array to be checked for missing values
        nsam (int): Total number of samples in the array
        nodata (int or str), optional: Value representing no-data (default is 256)
        threshld (float), optional: Threshold for proportion of no-data values (default is 0.01)

        Returns:
        --------
        bool
            True if the proportion of invalid values exceeds thresholds, False otherwise
        """
        inarrSum = np.nanmean(inarr, axis=2)
        if str(nodata) == 'nan':
            nodata = 256
        pcnt = np.count_nonzero(inarrSum == nodata)
        prop = (1.0 * pcnt) / (1.0 * nsam)
        if prop > threshld:
            return True
        pcnt = np.count_nonzero(np.isnan(inarr))
        prop = (1.0 * pcnt) / (1.0 * nsam * 3)
        if prop > 0.0001:
            print('prop: no data >0.0001+++++++++++++++++++++++++++++++++++++++=')
            return True
        if np.ma.count_masked(inarr) > 0:
            print('masked!!!!!!!')
            return True
        return False

    def overSampling(self, img_id, threshold, nodata, nsample, tpath, imgref, tmaskref, 
                     tsize, border_size, patchsize, rstep, cstep,fprop=0.1,nprop=0.006,sprop=0.66):
        """
         Perform oversampling of image patches with specific sampling criteria.

        This method extracts patches from an image, with a focus on capturing positive instances
        (patches with significant non-zero mask values) and handling edge cases near image
        boundaries.

        Args:
        -----------
        img_id (str) : Identifier for the current image
        threshold (float): Minimum proportion of non-zero values required for a positive instance
        nodata (int): Value representing no-data in the image
        nsample (int): Total number of samples in the patch
        tpath (str): Target path for saving sampled patches
        imgref (np.ndarray): Reference image array
        tmaskref (np.ndarray): Reference mask array
        tsize (tuple): Total image size (rows, columns)
        border_size (int): Size of the border around the patch
        patchsize (int): Size of the image patches to extract
        rstep (int): Row step size for sampling
        cstep (int): Column step size for sampling
        fprop (float): Probability of skipping a full positive instance (default is 0.1)
        nprop (float): Probability of including a full negative instance (default is 0.006)
        sprop (float): Probability of sampling any sample (default is 0.66)

        Notes:
        ------
        - Randomly samples patches with a very low probability for negative instances
        - Saves patches as .npz files in the specified target path
        - Uses garbage collection to manage memory
        """

        counter = 1
        tsize_r, tsize_c = tsize
        tnsample = (patchsize + border_size * 2) * (patchsize + border_size * 2)
        # sprint("tnsample:",tnsample,",side:",patchsize+border_size * 2)
        imgid_root = re.sub(self.imgexts [0], '', img_id)
        tpath_img = tpath  #+ "/" + imgid_notif
        if not os.path.exists(tpath_img):
            os.mkdir(tpath_img)
        for i in range(0, tsize_r + 1, rstep):
            for j in range(0, tsize_c + 1, cstep):
                ifm = i  #
                jfm = j
                it = i + patchsize + border_size * 2  #
                jt = j + patchsize + border_size * 2
                if it > tsize_r:  #
                    it = tsize_r
                    ifm = tsize_r - patchsize - border_size * 2
                if jt > tsize_c:
                    jt = tsize_c
                    jfm = tsize_c - patchsize - border_size * 2
                ysam = tmaskref[ifm:it, jfm:jt]
                x = imgref[ifm:it, jfm:jt, :]
                y = tmaskref[ifm:it, jfm:jt]                
                npos =  (np.sum(ysam>0)*1.0 if self.multicls else np.sum(ysam)*1.0) / nsample 
                if npos>=0.999 and random.rand()<=fprop or random.rand()>=sprop: 
                    continue                         
                ispositive = npos >= threshold
                # print("x shape:",x.shape[0],",",x.shape[1])
                if not self.val2MissVal(x, tnsample, nodata):
                    if ispositive or (not ispositive and random.rand() < nprop):  # or not lastPositive:
                        mfile = tpath_img + "/" + imgid_root + "-" + str(counter) + ".npz"
                        np.savez(mfile, img=x, mask=y)  #
                        counter += 1
                del x, y  #
                gc.collect()  #

    def sampatchBFl(self, img_id, key, sampleScheme, tpath,mask_id=None,fprop=0.1,nprop=0.006,sprop=0.66):
        """
         Sample patches for a specific image and class key.
        This method loads an image and its corresponding mask, preprocesses
        them, and extracts patches based on the specified sampling scheme.

        Parameters:
        -----------
        img_id (str): Identifier for the current image
        key (int): Class key for patch sampling
        sampleScheme (dict):
            Dictionary containing sampling parameters
            - 'scaling': Image scaling factor
            - 'patchsize': Size of patches to extract
            - 'border_size': Border size around patches
            - 'oversamplingstep': Step size for patch sampling
        tpath (str) Target path for saving sampled patches
        fprop (float): Probability of skipping a full positive instance
        nprop (float): Probability of including a full negative instance
        sprop (float): Probability of sampling any sample
        """
        scaling = sampleScheme['scaling']
        patchsize = sampleScheme['patchsize']
        border_size = sampleScheme['border_size']
        oversamplingstep = sampleScheme['oversamplingstep']

        imgfl = self.imgpath + '/' + img_id
        if mask_id is None:
            labelfl = self.labpath + '/' + img_id
        else:
            labelfl = self.labpath + '/' + mask_id
        if not os.path.isfile(labelfl):
            print(f'labelfl: {labelfl} does not exist!!!')
            return
        if not is_readable(imgfl) or not is_readable(labelfl):
            print(f'imgfl: {imgfl} or labelfl: {labelfl} is not readable')
            return
        with rasterio.open(imgfl, 'r+') as ds:  #
            if scaling == 1:  # scaling
                img = ds.read()
            else:
                img = ds.read(
                    out_shape=(
                        ds.count,  #
                        int(ds.height * scaling),  #
                        int(ds.width * scaling)  #
                    ),
                    resampling=Resampling.bilinear  #
                )

        with rasterio.open(labelfl, 'r+') as dsmask:  #
            if scaling == 1:
                tmask = dsmask.read(masked=True)
            else:
                tmask = dsmask.read(
                    out_shape=(
                        dsmask.count,
                        int(dsmask.height * scaling),
                        int(dsmask.width * scaling)
                    ),
                    resampling=Resampling.bilinear
                )
        print('img:', img.shape, 'mask:', tmask.shape)  #
        tmask = np.moveaxis(tmask, 0, -1)  #
        if self.clsmapDf['key'].max() > 1:
            tmask = self.label2intbyonehot(tmask)
        print('img.shape:', img.shape, ';tmask.shape:', tmask.shape, )
        print('dsimg.nodata:', ds.nodata, ';dsmask.nodata:', dsmask.nodata)  #
        if key!=None:            
            tmask[tmask != key] = 0
            tmask[tmask == key] = 1
        print('tmask:', tmask.shape)
        threshold = 0.166
        nsample = float((patchsize + 2 * border_size) * (patchsize + 2 * border_size))
        imgref = np.moveaxis(img, 0, -1)
        # print('tmask:',tmask.shape)
        tmaskref = tmask  # .data
        print('tmaskref:', tmaskref.shape)
        tmaskref[((np.isnan(tmaskref)) | (tmaskref == dsmask.nodata))] = 0  #
        ispos = np.nansum(tmaskref) > 1
        tsize_r = imgref.shape[0]
        tsize_c = imgref.shape[1]
        tsize = (tsize_r, tsize_c)
        if ispos:
            rstep, cstep = oversamplingstep, oversamplingstep
            self.overSampling(img_id, threshold, ds.nodata, nsample, tpath, imgref, tmaskref, tsize, 
                              border_size, patchsize, rstep, cstep,fprop,nprop,sprop)
        return

    def label2intbyonehot(self, inmask):
        """
         Convert semantic label mask to integer-encoded class indices.
            This method transforms a multi-channel semantic mask with RGB color
            values into a single-channel integer index representation.
            Parameters:
            -----------
            inmask (np.ndarray): Input semantic label mask with RGB color values

            Returns:
            --------
            np.ndarray
                Integer-encoded class index array where each pixel is assigned
                to the class with matching RGB values
        """
        semantic_map = []
        for col in self.clsmapDf[['r', 'g', 'b']].values:
            equality = np.equal(inmask, col)
            class_map = np.all(equality, axis=-1)  #
            semantic_map.append(class_map)
        semantic_map = np.stack(semantic_map, axis=-1)  #
        semantic_map_index = np.argmax(semantic_map, axis=-1)  #
        return semantic_map_index

    def samallpatchBFl(self, tbpath,fprop=0.1,nprop=0.006,sprop=0.66):
        """
         Sample patches for all non-background classes across all images.
        This method orchestrates the patch sampling process by:
        1. Configuring sampling schemes for non-background classes
        2. Creating output directories
        3. Initiating parallel processing for patch extraction

        Args:
        -----------
        tbpath (str):Base target path for saving sampled patches
        """
        samdsetsConfig = {}
        for key in self.clsmapDf['key']:
            if key != 0:
                samdsetsConfig[key] = [{'scaling': 1, 'patchsize': self.patchsize, 'border_size': self.border,
                      'oversamplingstep': 224}]
        for key, schemes in samdsetsConfig.items():
            tPath = tbpath + '/' + str(self.clsmapDf['name'][key])
            if not os.path.exists(tPath):  # 判断路径是否存在
                os.mkdir(tPath)
            for i in range(len(schemes)):
                tschPath = tPath + '/scheme' + str(i)
                if os.path.exists(tschPath):
                    shutil.rmtree(tschPath, ignore_errors=True)
                os.mkdir(tschPath)
                ascheme = schemes[i]
                pd.DataFrame(ascheme, index=[key]).to_csv(tschPath + '/tscheme.csv')
                print("starting ", key, " No. ", i, "... ...")
                self.startMProcess(ascheme, key, tschPath,fprop,nprop,sprop)
                print("End ", key, " No. ", i, "! ")

    def sammulticlspatchBFl(self, tbpath,fprop=0.1,nprop=0.006,sprop=0.66):
        """
         Sample patches for all non-background classes across all images.
        This method orchestrates the patch sampling process by:
        1. Configuring sampling schemes for non-background classes
        2. Creating output directories
        3. Initiating parallel processing for patch extraction

        Args:
        -----------
        tbpath (str):Base target path for saving sampled patches
        """
        samdsetsConfig = {'scaling': 1, 'patchsize': self.patchsize, 'border_size': self.border,
                      'oversamplingstep': 224}
        tschPath = tbpath + '/scheme_multicls'
        if os.path.exists(tschPath):
            shutil.rmtree(tschPath, ignore_errors=True)
        if not os.path.exists(tschPath):  # 判断路径是否存在
            os.mkdir(tschPath)
        pd.DataFrame(samdsetsConfig, index=[0]).to_csv(tschPath + '/tscheme.csv')
        self.startMProcess(samdsetsConfig, key=None, tschPath=tschPath, fprop=fprop, nprop=nprop, sprop=sprop)
        
    def subTrain(self, istart, iend, ascheme, key, tschPath,fprop=0.1,nprop=0.006,sprop=0.66):
        """
         Subprocess for parallel patch sampling across a subset of images.

        This method is a worker function for parallel processing, sampling
        patches for a specific range of images.

        Args:
        -----------
        istart (int): Starting index of images to process
        iend (int):  Ending index of images to process
        ascheme (dict): Sampling scheme parameters
        key (int): Class key for patch sampling
        tschPath (str): Target path for saving sampled patches for this subprocess
        """
        p = multiprocessing.current_process()
        print("Starting process " + p.name + ", pid=" + str(p.pid) + " ... ...")
        nduty = iend - istart
        for i in range(istart, iend):
            img_id = self.imgids[i]
            mask_id = None if self.maskids is None else self.maskids[i]
            self.sampatchBFl(img_id, key, ascheme, tschPath,mask_id,fprop,nprop,sprop)

    def startMProcess(self, ascheme, key, tschPath, fprop=0.1, nprop=0.006, sprop=0.66):
        """
        Initiate multiprocessing for parallel patch sampling.

        This method distributes image processing across multiple CPU cores,
        creating and managing parallel processes for efficient patch extraction.

        Parameters:
        -----------
        ascheme (dict): Sampling scheme parameters
        key (int): Class key for patch sampling
        tschPath (str): Target path for saving sampled patches

        Notes:
        ------
        - Divides images equally among available CPU cores
        - Uses daemon processes for background execution
        - Waits for all processes to complete
        Returns:

        """
        n = len(self.imgids)
        nTime = int(math.floor(n / self.ncore))
        print(str(self.ncore) + " cores for " + str(n) + " duties; each core has about " + str(nTime) + " duties")
        processes = []
        for t in range(0, self.ncore):
            istart = t * nTime
            iend = (t + 1) * nTime
            if t == (self.ncore - 1):
                iend = n
            print('istart:', istart, '; iend:', iend)
            p = Process(name=str(t), target=self.subTrain,
                        args=(istart, iend, ascheme, key, tschPath,fprop,nprop,sprop))  #
            p.daemon = True  #
            p.start()  #
            processes.append(p)
        for p in processes:
            p.join()