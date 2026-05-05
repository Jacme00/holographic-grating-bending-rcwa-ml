# -*- coding: utf-8 -*-
"""
Created on Tue Sep  5 11:18:53 2023

@author: JAUMECOLOMINAMARTINE
"""
import random
import numpy as np
import matplotlib.pyplot as plt

pattern1 = np.load('patternintrpld11111gay.npy')
pattern2 = np.load('patternintrpld11111gay1.npy')
pattern3 = np.load('patternintrpld11111gay11.npy')
pattern4 = np.load('patternintrpld11111gay111.npy')
pattern5 = np.load('patternintrpld11111gay1111.npy')
yeeey = np.append(pattern1,pattern2, axis=0)
yeeey = np.append(yeeey,pattern3, axis=0)
yeeey = np.append(yeeey,pattern4, axis=0)
yeeey = np.append(yeeey,pattern5, axis=0)
np.save('pattern20kgay11.npy', yeeey)

features1 = np.load('bateriafeatures1111gay.npy')
features2 = np.load('bateriafeatures1111gay1.npy')
features3 = np.load('bateriafeatures1111gay11.npy')
features4 = np.load('bateriafeatures1111gay111.npy')
features5 = np.load('bateriafeatures1111gay1111.npy')
yeeeyfeatures1 = np.append(features1,features2, axis=0)
yeeeyfeatures = np.append(yeeeyfeatures1,features3, axis=0)
yeeeyfeatures = np.append(yeeeyfeatures,features4, axis=0)
yeeeyfeatures = np.append(yeeeyfeatures,features5, axis=0)
np.save('features20kgay11.npy', yeeeyfeatures)