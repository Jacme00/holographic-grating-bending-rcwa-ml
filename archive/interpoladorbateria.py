# -*- coding: utf-8 -*-
"""
Created on Tue Jul 18 10:52:04 2023

@author: Jaume
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

def Snell(n1, n2, theta1):
    return np.arcsin(n1*np.sin(theta1)/n2)

def DecToRad(angle):
    return angle*np.pi/180
def RadToDec(angle):
    return angle*180/np.pi

def deg_to_rad(angle):
    return angle*np.pi/180

ana = np.load('bateriapattern1111gay1111.npy')
anathetas = np.load('bateriathetas1111gay1111.npy')

anathetas = anathetas*180/np.pi
newthetas = np.linspace(-9,59,70)
yey=np.zeros(np.shape(ana))
for yy in range(yey.shape[0]):
    interpolator=interp1d(anathetas,ana[yy])
    yey[yy]=interpolator(newthetas)
np.save('patternintrpld11111gay1111.npy', yey)
    