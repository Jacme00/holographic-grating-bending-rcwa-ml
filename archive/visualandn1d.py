# -*- coding: utf-8 -*-
"""
Created on Mon May  6 10:22:33 2024

@author: JAUMECOLOMINAMARTINE
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Jul 27 12:08:00 2023

@author: JAUMECOLOMINAMARTINE
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


class Reshape(torch.nn.Module):
  def __init__(self, *shape):
    super(Reshape, self).__init__()
    self.shape = shape

  def forward(self, x):
    return x.reshape(*self.shape)



# Load the entire model (including architecture) from the saved file
model = torch.load('modelcego3hello1111cnv1dandn1andd3.pt')
model.eval()  # Set the model to evaluation mode

# Load the entire model (including architecture) from the saved file
model1 = torch.load('modelcego3gay1111cnv1dhey2.pt')
model1.eval()  # Set the model to evaluation mode


# Load the entire model (including architecture) from the saved file

model2 = torch.load('modelcego3gay1FNN3p9.pt')
model2.eval()  # Set the model to evaluation mode

# Load the entire model (including architecture) from the saved file
model3 = torch.load('modelcego3gay1FNN5p9.pt')
model3.eval()  # Set the model to evaluation mode

thetas = np.load('bateriathetas11.npy')
pattern1 = np.load('pattern20kgay11.npy')
# pattern1=pattern1[:, ::2]
# thetas=thetas[ ::2]

# model4 = torch.load('modelcego3gay1111.pt')
# model4.eval()  # Set the model to evaluation mode

# for yy in range(pattern1.shape[0]):
#     pattern1[yy,:]=pattern1[yy,:]/np.max(pattern1[yy,:])
    
    

features1 = np.load('features20kgay11.npy')
# features3 = features1[:,3:]
features2=features1 #[:, :3]
features3 = features1[:,6]
features4= features3.reshape(-1, 1)
features2=features1[:, :3]
pattern3= np.append(pattern1,features4, axis=1)
# pattern3=pattern1


# Assuming features1[:, 3] and features1[:, 5] are your data
meand = np.mean(features1[:, 3])
meann1 = np.mean(features1[:, 5])
# Calculate the range of data
range_d = np.round(np.max(features1[:, 3]) - np.min(features1[:, 3]))
range_n1 = np.round(np.max(features1[:, 5]) - np.min(features1[:, 5]),2)

# Scale the data to range from -0.5 to 0.5
scaledd = ((features1[:, 3].reshape(-1, 1) - meand) / range_d) 
scaledn1 = ((features1[:, 5].reshape(-1, 1) - meann1) / range_n1)


features2= np.append(features2,scaledd, axis=1)
features2= np.append(features2,scaledn1, axis=1)



nump=pattern1.shape[1]
num=pattern3.shape[0]

param=np.zeros((num, 3))
pattern=np.zeros((num, nump))
Thetac1=np.zeros((num, nump))

      
# normalized_pattern = np.empty_like(pattern)

# # Loop through each pattern
# for i in range(pattern.shape[0]):
#     # Find the maximum value in the current pattern
#     max_value = np.max(pattern[i])
    
#     # Divide each value in the current pattern by the maximum value
#     normalized_pattern[i] = pattern[i] / max_value
        
# param_binary = np.where(param > 0.5, 1, 0)
# param_integer = (param_binary[:, 2] * 2 ** 2) + (param_binary[:, 1] * 2 ** 1) + param_binary[:, 0]    

# np.log10    
X_train=(pattern1[:17000,:])
y_train=features2[:17000]
X_test=(pattern1[17000:18000,:])
y_test=features2[17000:18000]

def preprocess_data(X, y):
  X_preprocessed = torch.reshape(torch.from_numpy(X).type(torch.float32), (-1, nump))
  y_preprocessed = torch.reshape(torch.from_numpy(y).type(torch.float32), (-1, 5))
  return X_preprocessed, y_preprocessed

def polynomial(x,coefficients):
    return coefficients[2] * x**3 + coefficients[1] * x**2 + coefficients[0] * x


def polynomial1(x,coefficients):
    return coefficients[2] * x**3 + coefficients[1] * x**2 +  0 * x



for selec in range(100):
    selec=selec+200
    xex,yey=preprocess_data(X_test[selec],y_test[selec])
    # model(xex)
    
    aa=model(xex).detach().numpy()
    coefnn=np.zeros(3)
    coefnn=aa[0,:3]
    coefver1=y_test[selec]
    coefver=np.zeros(3)
    coefver=coefver1[:3]
    x_values = np.linspace(0, 1, 100)
    y_valuesver = polynomial(x_values,coefver)*180/np.pi
    y_valuesnn = polynomial(x_values,coefnn)*180/np.pi
    y_valuesver1 = polynomial1(x_values,coefver)
    y_valuesnn1 = polynomial1(x_values,coefnn)
    
    # aa4=model4(xex).detach().numpy()
    # coefnn4=np.zeros(3)
    # coefnn4=aa4[0,:3]
    # coefver14=y_test[selec]
    # coefver4=np.zeros(3)
    # coefver4=coefver14[:3]
    # x_values4 = np.linspace(0, 1, 100)
    # y_valuesver4 = polynomial(x_values4,coefver4)*180/np.pi
    # y_valuesnn4 = polynomial(x_values4,coefnn4)*180/np.pi
    # y_valuesver14 = polynomial1(x_values4,coefver4)
    # y_valuesnn14 = polynomial1(x_values4,coefnn4)
    
    aa3=model3(xex).detach().numpy()
    coefnn3=np.zeros(3)
    coefnn3=aa3[0,:3]
    coefver13=y_test[selec]
    coefver3=np.zeros(3)
    coefver3=coefver13[:3]
    x_values3 = np.linspace(0, 1, 100)
    y_valuesver3 = polynomial(x_values3,coefver3)*180/np.pi
    y_valuesnn3 = polynomial(x_values3,coefnn3)*180/np.pi
    y_valuesver13 = polynomial1(x_values3,coefver3)
    y_valuesnn13 = polynomial1(x_values3,coefnn3)
    
    aa2=model2(xex).detach().numpy()
    coefnn2=np.zeros(3)
    coefnn2=aa2[0,:3]
    coefver12=y_test[selec]
    coefver2=np.zeros(3)
    coefver2=coefver12[:3]
    x_values2 = np.linspace(0, 1, 100)
    y_valuesver2 = polynomial(x_values2,coefver2)*180/np.pi
    y_valuesnn2 = polynomial(x_values2,coefnn2)*180/np.pi
    y_valuesver12 = polynomial1(x_values2,coefver2)
    y_valuesnn12 = polynomial1(x_values2,coefnn2)
    
    aa1=model1(xex).detach().numpy()
    coefnn1=np.zeros(3)
    coefnn1=aa1[0,:3]
    coefver11=y_test[selec]
    coefver1=np.zeros(3)
    coefver1=coefver1[:3]
    x_values1 = np.linspace(0, 1, 100)
    y_valuesver1 = polynomial(x_values1,coefver1)*180/np.pi
    y_valuesnn1 = polynomial(x_values1,coefnn1)*180/np.pi
    y_valuesver11 = polynomial1(x_values1,coefver1)
    y_valuesnn11 = polynomial1(x_values1,coefnn1)
    
    plt.plot(x_values1, y_valuesnn1, label="Model 2 (3p CNN) predicted bending", color='blue')
    plt.plot(x_values, y_valuesnn, label="Model 3 (5p CNN) predicted bending", color='orange')
    plt.scatter(x_values3, y_valuesnn3, label="Model 4 (5p FNN) predicted bending", marker='x', color='green', s=10)
    plt.scatter(x_values2, y_valuesnn2, label="Model 1 (3p, FNN) predicted bending", marker='x', color='purple', s=10)
    # plt.scatter(x_values4, y_valuesnn4, label="Model 5 ver2 (3p, FNN) predicted bending", marker='x', color='black', s=10)
    plt.plot(x_values, y_valuesver, label="True bending", color='red')
    # plt.plot(x_values, y_valuesnn1, label="Model predicted bending sense a1")
    # plt.plot(x_values, y_valuesver1, label="True bending sense a1")
    plt.ylim(-0.7*180/np.pi, 0.7*180/np.pi)
    plt.xlabel("z/d ")
    plt.ylabel("phase (degrees)")
    plt.grid(True) 
    # Add labels and legend

    plt.legend()
    plt.show()

