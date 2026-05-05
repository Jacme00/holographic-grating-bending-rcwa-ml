# -*- coding: utf-8 -*-
"""
Created on Mon May  6 12:58:13 2024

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
model = torch.load('modelcego3hello1111cnv1dandn1andd9.pt')
model.eval()  # Set the model to evaluation mode

# Load the entire model (including architecture) from the saved file
model1 = torch.load('modelcego3gay1111cnv1dhey2.pt')
model1.eval()  # Set the model to evaluation mode


# Load the entire model (including architecture) from the saved file

model2 = torch.load('modelcego3gay1FNN3p10.pt')
model2.eval()  # Set the model to evaluation mode

# Load the entire model (including architecture) from the saved file
model3 = torch.load('modelcego3gay1FNN5p9.pt')
model3.eval()  # Set the model to evaluation mode

thetas = np.load('bateriathetas11.npy')
pattern1 = np.load('pattern20kgay11.npy')
# pattern1=pattern1[:, ::2]
# thetas=thetas[ ::2]

model4 = torch.load('modelcego3gay1111.pt')
model4.eval()  # Set the model to evaluation mode

  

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

        
X_train=(pattern1[:17000,:])
y_train=features2[:17000,:]
X_test=(pattern1[17000:18000,:])
y_test=features2[17000:18000,:]


def preprocess_data(X, y):
  X_preprocessed = torch.reshape(torch.from_numpy(X).type(torch.float32), (-1, nump))
  y_preprocessed = torch.reshape(torch.from_numpy(y).type(torch.float32), (-1, 5))
  return X_preprocessed, y_preprocessed

selec=200
xex,yey=preprocess_data(X_test,y_test)
# model(xex)

aa=model(xex).detach().numpy()
coefnn=np.zeros((1000, 5))
coefnn=aa[:,:5]
coefver1=y_test
coefver=np.zeros((1000, 5))
coefver=coefver1[:,:5]



aa4=model4(xex).detach().numpy()
coefnn4=np.zeros((1000, 5))
coefnn4=aa4[:,:5]



aa3=model3(xex).detach().numpy()
coefnn3=np.zeros((1000, 5))
coefnn3=aa3[:,:5]


aa2=model2(xex).detach().numpy()
coefnn2=np.zeros((1000, 5))
coefnn2=aa2[:,:5]


aa1=model1(xex).detach().numpy()
coefnn1=np.zeros((1000, 5))
coefnn1=aa1[:,:5]




# Calculate differences
diff_nn = coefnn - coefver[:,:5]
diff_nn1 = coefnn1 - coefver[:,:3]
diff_nn2 = coefnn2 - coefver[:,:3]
diff_nn3 = coefnn3 - coefver[:,:5]
# diff_nn4 = coefnn4 - coefver[:,:3]



# Calculate standard deviations and count outliers
std_diff_0_nn = np.std(diff_nn[:,0], axis=0)
std_diff_0_nn1 = np.std(diff_nn1[:,0], axis=0)
std_diff_0_nn2 = np.std(diff_nn2[:,0], axis=0)
std_diff_0_nn3 = np.std(diff_nn3[:,0], axis=0)
# std_diff_0_nn4 = np.std(diff_nn4[:,0], axis=0)

# Calculate standard deviations and count outliers
std_diff_1_nn = np.std(diff_nn[:,1])
std_diff_1_nn1 = np.std(diff_nn1[:,1], axis=0)
std_diff_1_nn2 = np.std(diff_nn2[:,1], axis=0)
std_diff_1_nn3 = np.std(diff_nn3[:,1], axis=0)
# std_diff_1_nn4 = np.std(diff_nn4[:,1], axis=0)

# Calculate standard deviations and count outliers
std_diff_2_nn = np.std(diff_nn[:,2], axis=0)
std_diff_2_nn1 = np.std(diff_nn1[:,2], axis=0)
std_diff_2_nn2 = np.std(diff_nn2[:,2], axis=0)
std_diff_2_nn3 = np.std(diff_nn3[:,2], axis=0)
# std_diff_2_nn4 = np.std(diff_nn4[:,2], axis=0)

# Calculate standard deviations and count outliers
std_diff_d_nn = np.std(diff_nn[:,3], axis=0)
std_diff_d_nn3 = np.std(diff_nn3[:,3], axis=0)

# Calculate standard deviations and count outliers
std_diff_n1_nn = np.std(diff_nn[:,4], axis=0)
std_diff_n1_nn3 = np.std(diff_nn3[:,4], axis=0)


std_diff_total_nn = np.std(diff_nn, axis=0)
std_diff_total_nn1 = np.std(diff_nn1, axis=0)
std_diff_total_nn2 = np.std(diff_nn2, axis=0)
std_diff_total_nn3 = np.std(diff_nn3, axis=0)

# Count outliers
outliers_diff_0_nn = np.sum(np.abs(diff_nn[:, 0]) > 0.3)#3 * std_diff_0_nn)
outliers_diff_0_nn1 = np.sum(np.abs(diff_nn1[:, 0]) > 0.3)#3 * std_diff_0_nn1)
outliers_diff_0_nn2 = np.sum(np.abs(diff_nn2[:, 0]) > 0.3)#3 * std_diff_0_nn2)
outliers_diff_0_nn3 = np.sum(np.abs(diff_nn3[:, 0]) > 0.3)#3 * std_diff_0_nn3)
# outliers_diff_0_nn4 = np.sum(np.abs(diff_nn4[:, 0]) > 4 * std_diff_0_nn4)

outliers_diff_1_nn = np.sum(np.abs(diff_nn[:, 1]) > 0.3)#3 * std_diff_1_nn)
outliers_diff_1_nn1 = np.sum(np.abs(diff_nn1[:, 1]) > 0.3)#3 * std_diff_1_nn1)
outliers_diff_1_nn2 = np.sum(np.abs(diff_nn2[:, 1]) > 0.3)#3 * std_diff_1_nn2)
outliers_diff_1_nn3 = np.sum(np.abs(diff_nn3[:, 1]) > 0.3)#3 * std_diff_1_nn3)
# outliers_diff_1_nn4 = np.sum(np.abs(diff_nn4[:, 1]) > 4 * std_diff_1_nn4)

outliers_diff_2_nn = np.sum(np.abs(diff_nn[:, 2]) > 0.08)#3 * std_diff_2_nn)
outliers_diff_2_nn1 = np.sum(np.abs(diff_nn1[:, 2]) > 0.08)#3 * std_diff_2_nn1)
outliers_diff_2_nn2 = np.sum(np.abs(diff_nn2[:, 2]) > 0.08)#3 * std_diff_2_nn2)
outliers_diff_2_nn3 = np.sum(np.abs(diff_nn3[:, 2]) > 0.08)#3 * std_diff_2_nn3)
# outliers_diff_2_nn4 = np.sum(np.abs(diff_nn4[:, 2]) > 4 * std_diff_2_nn4)

outliers_diff_d_nn = np.sum(np.abs(diff_nn[:, 3]) > 0.05)#3 * std_diff_d_nn)
outliers_diff_d_nn3 = np.sum(np.abs(diff_nn3[:, 3]) > 0.05)#3 * std_diff_d_nn3)

outliers_diff_n1_nn = np.sum(np.abs(diff_nn[:, 4]) > 0.05)#3 * std_diff_n1_nn)
outliers_diff_n1_nn3 = np.sum(np.abs(diff_nn3[:, 4]) > 0.05)#3 * std_diff_n1_nn3)

binss = 81
factor_ylim=0.55
hist_range = (-0.4, 0.4)

plt.figure(figsize=(12, 8))

# Histogram for coefnn
plt.subplot(221)
plt.hist(diff_nn[:, 0], bins=binss, range=hist_range, color='blue', alpha=0.7)
plt.title('Model 5p CNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 350*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_0_nn:.4f}\nOutliers: {outliers_diff_0_nn}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn1
plt.subplot(222)
plt.hist(diff_nn3[:, 0], bins=binss, range=hist_range, color='purple', alpha=0.7)
plt.title('Model 5p FNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 350*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_0_nn3:.4f}\nOutliers: {outliers_diff_0_nn3}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn2
plt.subplot(223)
plt.hist(diff_nn1[:, 0], bins=binss, range=hist_range, color='green', alpha=0.7)
plt.title('Model 3p CNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 350*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_0_nn1:.4f}\nOutliers: {outliers_diff_0_nn1}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn3
plt.subplot(224)
plt.hist(diff_nn2[:, 0], bins=binss, range=hist_range, color='red', alpha=0.7)
plt.title('Model 3p FNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 350*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_0_nn2:.4f}\nOutliers: {outliers_diff_0_nn2}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')



# Add big title
plt.suptitle('Histograms of Coefficient a1 Differences', fontsize=16)

plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 8))

# Histogram for coefnn
plt.subplot(221)
plt.hist(diff_nn[:, 1], bins=binss, range=hist_range, color='blue', alpha=0.7)
plt.title('Model 5p CNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 250*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_1_nn:.4f}\nOutliers: {outliers_diff_1_nn}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn1
plt.subplot(222)
plt.hist(diff_nn3[:, 1], bins=binss, range=hist_range, color='purple', alpha=0.7)
plt.title('Model 5p FNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 250*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_1_nn3:.4f}\nOutliers: {outliers_diff_1_nn3}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn2
plt.subplot(223)
plt.hist(diff_nn1[:, 1], bins=binss, range=hist_range, color='green', alpha=0.7)
plt.title('Model 3p CNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 250*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_1_nn1:.4f}\nOutliers: {outliers_diff_1_nn1}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn3
plt.subplot(224)
plt.hist(diff_nn2[:, 1], bins=binss, range=hist_range, color='red', alpha=0.7)
plt.title('Model 3p FNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 250*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_1_nn2:.4f}\nOutliers: {outliers_diff_1_nn2}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Add big title
plt.suptitle('Histograms of Coefficient a2 Differences', fontsize=16)

plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 8))

# Histogram for coefnn
plt.subplot(221)
plt.hist(diff_nn[:, 2], bins=binss, range=hist_range, color='blue', alpha=0.7)
plt.title('Model 5p CNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 450*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_2_nn:.4f}\nOutliers: {outliers_diff_2_nn}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn1
plt.subplot(222)
plt.hist(diff_nn3[:, 2], bins=binss, range=hist_range, color='purple', alpha=0.7)
plt.title('Model 5p FNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 450*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_2_nn3:.4f}\nOutliers: {outliers_diff_2_nn3}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')



# Histogram for coefnn2
plt.subplot(223)
plt.hist(diff_nn1[:, 2], bins=binss, range=hist_range, color='green', alpha=0.7)
plt.title('Model 3p CNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 450*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_2_nn1:.4f}\nOutliers: {outliers_diff_2_nn1}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn3
plt.subplot(224)
plt.hist(diff_nn2[:, 2], bins=binss, range=hist_range, color='red', alpha=0.7)
plt.title('Model 3p FNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 450*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_2_nn2:.4f}\nOutliers: {outliers_diff_2_nn2}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')



# Add big title
plt.suptitle('Histograms of Coefficient a3 Differences', fontsize=16)

plt.tight_layout()
plt.show()



# # errors

# loss_function = torch.nn.L1Loss()
# def preprocess_data11(X, y):
#   X_preprocessed = torch.reshape(torch.from_numpy(X).type(torch.float32), (-1, nump))
#   y_preprocessed = torch.reshape(torch.from_numpy(y).type(torch.float32), (-1, 3))
#   return X_preprocessed, y_preprocessed

# def get_batches11(X, y, batch_size, shuffle=False):
#   if shuffle:
#     shuffle_ids = np.random.permutation(len(X))
#     X = X[shuffle_ids].copy()
#     y = y[shuffle_ids].copy()
#   for i_picture in range(0, len(X), batch_size):
#     # Get batch and preprocess it:
#     batch_X = X[i_picture:i_picture + batch_size]
#     batch_y = y[i_picture:i_picture + batch_size]
    
#     # 'return' the batch (see the link above to
#     # better understand what 'yield' does)
#     yield preprocess_data11(batch_X, batch_y)
    
# for batch_X, batch_y in get_batches11(X_test, y_test,
#                                     batch_size=1000):

#   # Compute the loss
#   predictions = model1(batch_X) # compute the predictions
#   loss = loss_function(predictions, batch_y) # compute the loss


# yey=5
# batch_X5, batch_y5 = get_batches11(X_test, y_test, batch_size=100)

# predictions5 = model(batch_X5) # compute the predictions
# loss5 = loss_function(predictions5, batch_y5) # compute the loss



# Add big title



plt.figure(figsize=(12, 8))

# Histogram for coefnn
plt.subplot(221)
plt.hist(diff_nn[:, 3], bins=binss, range=hist_range, color='blue', alpha=0.7)
plt.title('Model 5p CNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 950*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_d_nn:.4f}\nOutliers: {outliers_diff_d_nn}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn1
plt.subplot(222)
plt.hist(diff_nn3[:, 3], bins=binss, range=hist_range, color='purple', alpha=0.7)
plt.title('Model 5p FNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 950*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_d_nn3:.4f}\nOutliers: {outliers_diff_d_nn3}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')




# Add big title
plt.suptitle('Histograms of Coefficient optical depth', fontsize=16)

plt.tight_layout()
plt.show()





plt.figure(figsize=(12, 8))

# Histogram for coefnn
plt.subplot(221)
plt.hist(diff_nn[:, 4], bins=binss, range=hist_range, color='blue', alpha=0.7)
plt.title('Model 5p CNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 850*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_n1_nn:.4f}\nOutliers: {outliers_diff_n1_nn}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')


# Histogram for coefnn1
plt.subplot(222)
plt.hist(diff_nn3[:, 4], bins=binss, range=hist_range, color='purple', alpha=0.7)
plt.title('Model 5p FNN')
plt.xlabel('Difference')
plt.ylabel('Freq')
# plt.xlim(-0.6, 0.6)
plt.ylim(0, 850*factor_ylim)
# Annotate with standard deviation and outliers count
plt.annotate(f'Std Dev: {std_diff_n1_nn3:.4f}\nOutliers: {outliers_diff_n1_nn3}', 
             xy=(0.95, 0.95), xycoords='axes fraction', ha='right', va='top')




# Add big title
plt.suptitle('Histograms of Coefficient modulation index', fontsize=16)

plt.tight_layout()
plt.show()


from tabulate import tabulate

diff_nn_abs=np.abs(diff_nn)
diff_nn_abs1=np.abs(diff_nn1)
diff_nn_abs2=np.abs(diff_nn2)
diff_nn_abs3=np.abs(diff_nn3)

mean=np.mean(diff_nn[:,2])
mean1=np.mean(diff_nn1[:,2])
mean2=np.mean(diff_nn2[:,2])
mean3=np.mean(diff_nn3[:,2])


L1_a0=np.mean(diff_nn_abs[:,0])
L1_a01=np.mean(diff_nn_abs1[:,0])
L1_a02=np.mean(diff_nn_abs2[:,0])
L1_a03=np.mean(diff_nn_abs3[:,0])

L1_a1=np.mean(diff_nn_abs[:,1])
L1_a11=np.mean(diff_nn_abs1[:,1])
L1_a12=np.mean(diff_nn_abs2[:,1])
L1_a13=np.mean(diff_nn_abs3[:,1])

L1_a2=np.mean(diff_nn_abs[:,2])
L1_a21=np.mean(diff_nn_abs1[:,2])
L1_a22=np.mean(diff_nn_abs2[:,2])
L1_a23=np.mean(diff_nn_abs3[:,2])

L1_d=np.mean(diff_nn_abs[:,3])
L1_d3=np.mean(diff_nn_abs3[:,3])

L1_n1=np.mean(diff_nn_abs[:,4])
L1_n13=np.mean(diff_nn_abs3[:,4])

L1_total=np.mean(diff_nn_abs[:,:])
L1_total1=np.mean(diff_nn_abs1[:,:])
L1_total2=np.mean(diff_nn_abs2[:,:])
L1_total3=np.mean(diff_nn_abs3[:,:])

L1_totalbending=np.mean(diff_nn_abs[:,:3])
L1_totalbending1=np.mean(diff_nn_abs1[:,:3])
L1_totalbending2=np.mean(diff_nn_abs2[:,:3])
L1_totalbending3=np.mean(diff_nn_abs3[:,:3])




# Example data
headers = ["Parameter", "error_5p_CNN", "error_3p_CNN","error_5p_FNN","error_3p_FNN"]
data = [
    ["a1", L1_a0, L1_a01, L1_a03, L1_a02],
    ["a2", L1_a1, L1_a11, L1_a13, L1_a12],
    ["a3", L1_a2, L1_a21, L1_a23, L1_a22],
    ["d", L1_d, "-", L1_d3, "-"],
    ["n1", L1_n1, "-", L1_n13, "-"],
    ["total bending", L1_totalbending, L1_totalbending1, L1_totalbending3, L1_totalbending2],
    ["total", L1_total, L1_total1, L1_total3, L1_total2]
]


# Create table
table = tabulate(data, headers=headers)

# Print table
print(table)



# Example data
headers = ["Parameter", "sd_5p_CNN", "sd_3p_CNN","sd_5p_FNN","sd_3p_FNN"]
data = [
    ["a1", std_diff_0_nn, std_diff_0_nn1, std_diff_0_nn3, std_diff_0_nn2],
    ["a2", std_diff_1_nn, std_diff_1_nn1, std_diff_1_nn3, std_diff_1_nn2],
    ["a3", std_diff_2_nn, std_diff_2_nn1, std_diff_2_nn3, std_diff_2_nn2],
    ["d", std_diff_d_nn, "-", std_diff_d_nn3, "-"],
    ["n1", std_diff_n1_nn, "-", std_diff_n1_nn3, "-"],

]


# Create table
table = tabulate(data, headers=headers)

# Print table
print(table)



# Example data
headers = ["Parameter", "outliers_5p_CNN", "outliers_3p_CNN","outliers_5p_FNN","outliers_3p_FNN"]
data = [
    ["a1", outliers_diff_0_nn, outliers_diff_0_nn1, outliers_diff_0_nn3, outliers_diff_0_nn2],
    ["a2", outliers_diff_1_nn, outliers_diff_1_nn1, outliers_diff_1_nn3, outliers_diff_1_nn2],
    ["a3", outliers_diff_2_nn, outliers_diff_2_nn1, outliers_diff_2_nn3, outliers_diff_2_nn2],
    ["d", outliers_diff_d_nn, "-", outliers_diff_d_nn3, "-"],
    ["n1", outliers_diff_n1_nn, "-", outliers_diff_n1_nn3, "-"],

]


# Create table
table = tabulate(data, headers=headers)

# Print table
print(table)



























# Example data
headers = ["Parameter", "error_5p_CNN","error_5p_FNN"]
data = [
    ["a1", L1_a0, L1_a03],
    ["a2", L1_a1, L1_a13],
    ["a3", L1_a2, L1_a23],
    ["d", L1_d, L1_d3],
    ["n1", L1_n1, L1_n13],
    ["total bending", L1_totalbending, L1_totalbending3],
    ["total", L1_total, L1_total3]
]


# Create table
table = tabulate(data, headers=headers)

# Print table
print(table)



# Example data
headers = ["Parameter", "sd Hybrid","sd FNN"]
data = [
    ["a1", std_diff_0_nn, std_diff_0_nn3],
    ["a2", std_diff_1_nn, std_diff_1_nn3],
    ["a3", std_diff_2_nn, std_diff_2_nn3],
    ["d", std_diff_d_nn, std_diff_d_nn3],
    ["n1", std_diff_n1_nn, std_diff_n1_nn3],

]


# Create table
table = tabulate(data, headers=headers)

# Print table
print(table)



# Example data
headers = ["Parameter", "outliers Hybrid","outliers FNN"]
data = [
    ["a1", outliers_diff_0_nn, outliers_diff_0_nn3],
    ["a2", outliers_diff_1_nn, outliers_diff_1_nn3],
    ["a3", outliers_diff_2_nn, outliers_diff_2_nn3],
    ["d", outliers_diff_d_nn, outliers_diff_d_nn3],
    ["n1", outliers_diff_n1_nn, outliers_diff_n1_nn3],

]


# Create table
table = tabulate(data, headers=headers)

# Print table
print(table)


