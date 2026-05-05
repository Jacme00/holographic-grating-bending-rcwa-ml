# -*- coding: utf-8 -*-
"""
Created on Fri May  3 12:09:19 2024

@author: JAUMECOLOMINAMARTINE
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Mar  6 15:57:56 2024

@author: JAUMECOLOMINAMARTINE
"""

# -*- coding: utf-8 -*-
"""
Created on Mon Jun 26 09:56:37 2023

@author: Jaume
"""
"""
Created on Mon Jul 25 10:23:16 2022

@author: Jaume
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Jun  9 10:13:10 2022

@author: Jaume
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import plotly.express as px
import scipy.io
import time
import torch.nn.init as init

# thetas = np.load('bateriathetas11.npy')
pattern1 = np.load('pattern20kgay11.npy')
# pattern1=pattern1[:, ::2]
# thetas=thetas[ ::2]

# for yy in range(pattern1.shape[0]):
#     pattern1[yy,:]=pattern1[yy,:]/np.max(pattern1[yy,:])
    
    

features1 = np.load('features20kgay11.npy')
# features3 = features1[:,3:]
# features2=features1 #[:, :3]

# features3 = features1[:,6]
# features4= features3.reshape(-1, 1)

# pattern3= np.append(pattern1,features4, axis=1)
pattern3=pattern1
features2=features1[:, :3]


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

nump=pattern3.shape[1]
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
X_train=(pattern3[:17000,:])
y_train=features2[:17000]
X_test=(pattern3[17000:18000,:])
y_test=features2[17000:18000]

# plt.plot(thetas*180/np.pi, pattern1[1,:])
# plt.show()     
 
    

n0 = 1.63

class Reshape(torch.nn.Module):
  def __init__(self, *shape):
    super(Reshape, self).__init__()
    self.shape = shape

  def forward(self, x):
    return x.reshape(*self.shape)

def preprocess_data(X, y):
  X_preprocessed = torch.reshape(torch.from_numpy(X).type(torch.float32), (-1, nump))
  y_preprocessed = torch.reshape(torch.from_numpy(y).type(torch.float32), (-1, 5))
  return X_preprocessed, y_preprocessed

# processed_X, processed_y = preprocess_data(X_train,y_train)
# processed_Xtest, processed_ytest = preprocess_data(X_test,y_test)
'''
# Defining the loss function:
loss_function = torch.nn.CrossEntropyLoss()

# Defining the model
input_size = 200 # number of pixels per image
output_size = 1 # number of classes


model = torch.nn.Linear(in_features=input_size,
                        out_features=output_size)
processed_X, processed_y = preprocess_data(X_train[:100], y_train[:100])

assert processed_X.min().item() >= 0 and \
       processed_X.max().item() <= 1, "Make sure your input is >= 0 and <= 1"

class_scores = model(processed_X)
print("Loss is:", loss_function(class_scores, processed_y).item())

'''
#############################
###################<<<<<<< Batch generator
# (here's a very brief description of what python generators are:
# https://stackoverflow.com/a/231855/3801744)


def get_batches(X, y, batch_size, shuffle=False):
  if shuffle:
    shuffle_ids = np.random.permutation(len(X))
    X = X[shuffle_ids].copy()
    y = y[shuffle_ids].copy()
  for i_picture in range(0, len(X), batch_size):
    # Get batch and preprocess it:
    batch_X = X[i_picture:i_picture + batch_size]
    batch_y = y[i_picture:i_picture + batch_size]
    
    # 'return' the batch (see the link above to
    # better understand what 'yield' does)
    yield preprocess_data(batch_X, batch_y)
 
#############
###########<<<<<<< We'll add one more utility to keep track of loss values and plot them at each epoch:
    
from IPython.display import clear_output

class Logger:
  def __init__(self):
    self.train_loss_batch = []
    self.train_loss_epoch = []
    self.test_loss_batch = []
    self.test_loss_epoch = []
    self.train_batches_per_epoch = 0
    self.test_batches_per_epoch = 0
    self.epoch_counter = 0

  def fill_train(self, loss):
    self.train_loss_batch.append(loss)
    self.train_batches_per_epoch += 1

  def fill_test(self, loss):
    self.test_loss_batch.append(loss)
    self.test_batches_per_epoch += 1

  def finish_epoch(self):
    self.train_loss_epoch.append(np.mean(
        self.train_loss_batch[-self.train_batches_per_epoch:]
    ))
    self.test_loss_epoch.append(np.mean(
        self.test_loss_batch[-self.test_batches_per_epoch:]
    ))
    self.train_batches_per_epoch = 0
    self.test_batches_per_epoch = 0
    
    clear_output()
  
    print("epoch #{} \t train_loss: {:.6f} \ttest_loss: {:.6f} \te_time: {:.3f} s.".format(
          self.epoch_counter,
          self.train_loss_epoch[-1],
          self.test_loss_epoch[-1],
          elapsed_time
      ), "LR:", learning_rate)
    
    self.epoch_counter += 1
    # plt.ion()
    # plt.figure(figsize=(11, 5))
    # plt.subplot(1, 2, 2)
    # plt.plot(self.train_loss_epoch, label='average train loss')
    # plt.plot(self.test_loss_epoch , label='average test loss' )
    # plt.legend()
    # plt.xlabel('# epoch')
    # plt.ylabel('loss')
    
    # plt.figure(figsize=(11, 5))
    
    # plt.subplot(1, 2, 1)
    # plt.plot(self.train_loss_batch, label='train loss')
    # plt.xlabel('# batch iteration')
    # plt.ylabel('loss')
    # plt.legend()
    
    # plt.subplot(1, 2, 2)
    # plt.plot(self.train_loss_epoch, label='average train loss')
    # plt.plot(self.test_loss_epoch , label='average test loss' )
    # plt.legend()
    # plt.xlabel('# epoch')
    # plt.ylabel('loss')
    
    plt.show()
    
    
   ################
   
    '''
    plt.close("all")
    
    f=plt.figure(1,figsize=(11, 5))
    f
    plt.subplot(1,2,1)
    plt.plot(Theta,model(processed_Xtest).detach().numpy()[-13])
    plt.subplot(1,2,1)
    plt.plot(Theta,processed_ytest[-13])
    
    
    plt.show();
    
    figure, axis = plt.subplots(2, 2,figsize=(33, 15))
    axis[0, 0].plot(Theta,model(processed_Xtest).detach().numpy()[-10])
    axis[0, 0].plot(Theta,processed_ytest[-10])
    
    
    axis[1, 0].plot(Theta,model(processed_Xtest).detach().numpy()[-11])
    axis[1, 0].plot(Theta,processed_ytest[-11])
    
    
    axis[0, 1].plot(Theta,model(processed_Xtest).detach().numpy()[-12])
    axis[0, 1].plot(Theta,processed_ytest[-12])
    
    
    axis[1, 1].plot(self.train_loss_epoch, label='average train loss')
    axis[1, 1].plot(self.test_loss_epoch , label='average test loss' )
    
    
    plt.show()
    '''
##########################   
#########<<<<<<<<<<<<<< Defining the loss function:
loss_function = torch.nn.MSELoss()

# Defining the model
# model = torch.nn.Sequential(

#     torch.nn.Linear(input_size, 128),
#     torch.nn.Dropout(0.01),
#     # torch.nn.BatchNorm1d(128),
#     torch.nn.ReLU(),
#     torch.nn.Linear(128, 100),
#     torch.nn.Dropout(0.01),
#     # torch.nn.BatchNorm1d(128),
#     torch.nn.ReLU(),
#     torch.nn.Linear(100, 64),
#     torch.nn.Dropout(0.01),
#     torch.nn.ReLU(),
#     torch.nn.Linear(64, 32),
#     torch.nn.Dropout(0.01),
#     torch.nn.ReLU(),
#     torch.nn.Linear(32, output_size)
# ) 

input_size = nump # number of pixels per image
output_size = 3 # number of classes

# model = torch.nn.Sequential(
#     torch.nn.Linear(input_size, 128),
#     torch.nn.ReLU(),
#     torch.nn.Dropout(0.1),
#     torch.nn.Linear(128, 64),  # Increase the number of neurons in this layer
#     torch.nn.ReLU(),
#     torch.nn.Dropout(0.1),
#     torch.nn.Linear(64, 32),
#     torch.nn.ReLU(),
#     torch.nn.Linear(32, 32),  # Increase the number of neurons in this layer
#     torch.nn.ReLU(),
#     torch.nn.Linear(32, output_size)
# )

# model = torch.nn.Sequential(
#             Reshape(-1, 1 , 70),
#             torch.nn.Conv1d(in_channels=1,
#                             out_channels=30,
#                             kernel_size=7,
#                             padding=3),
#             torch.nn.Dropout(0.1),
#             torch.nn.ReLU(),
#             torch.nn.MaxPool1d(4),
#             Reshape(-1, 510),
#             torch.nn.Linear(510, 70),
#             torch.nn.ReLU(),
#             Reshape(-1, 1, 70),
#             torch.nn.Conv1d(in_channels=1,
#                             out_channels=16,
#                             kernel_size=7,
#                             padding=3),
#             torch.nn.Dropout(0.1),
#             torch.nn.ReLU(),
#             torch.nn.MaxPool1d(4),    
#             Reshape(-1, 272),
#             torch.nn.Linear(272, 125),
#             torch.nn.ReLU(),
#             torch.nn.Linear(125, 5)
#         )


model = torch.nn.Sequential(
    Reshape(-1, 1 , 70),
    torch.nn.Conv1d(in_channels=1,
                    out_channels=64,
                    kernel_size=7,
                    padding='same'),
    torch.nn.ReLU(),
    torch.nn.MaxPool1d(2),
    torch.nn.Conv1d(in_channels=64,
                    out_channels=128,
                    kernel_size=7,
                    padding='same'),
    torch.nn.ReLU(),
    torch.nn.MaxPool1d(2),
    Reshape(-1, 2176),  # Adjust the reshape dimension based on the last max pool output
    torch.nn.Linear(2176, 512),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.2),
    torch.nn.Linear(512, 256),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.2),
    torch.nn.Linear(256, 5)  # Removed activation function here
)

# model = torch.nn.Sequential(
#     Reshape(-1, 1, 70),
#     torch.nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, padding=3),
#     # torch.nn.MaxPool1d(kernel_size=2),
#     torch.nn.ReLU(),
#     torch.nn.Dropout(0.1),
#     torch.nn.Conv1d(in_channels=32, out_channels=1, kernel_size=3, padding=1),  # Increased neurons in this layer
#     torch.nn.ReLU(),
#     # torch.nn.Upsample(scale_factor=2, mode='nearest'),
#     torch.nn.Linear(70 , output_size)
# )

# loadname='modelcego.pt'
# model = torch.load(loadname)

# # Xavier/Glorot initialization for each layer
# for layer in model.children():
#     if isinstance(layer, torch.nn.Linear):
#         init.xavier_uniform_(layer.weight)
#         if layer.bias is not None:
#             layer.bias.data.fill_(0.01)  # You can set any bias value you want


# Setting up the optimizer
learning_rate = 0.00001
weight_decay = 0.005
# clip_value = 10.0

optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate,momentum=0.8)
# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
# optimizer.load_state_dict(torch.load('modelcego3gay1.pt'))

######################
#####################LEARNING PROCESS
n_epochs = 2000
batch_size=100

logger = Logger()


for i_epoch in range(n_epochs):
    
  start_time = time.time()
  for batch_X, batch_y in get_batches(X_train, y_train,
                                      batch_size=batch_size,
                                      shuffle=True):
    
    # Compute the loss, zero the gradients, and make an optimization step
    predictions = model(batch_X) # compute the predictions
    loss = loss_function(predictions, batch_y) # compute the loss
    logger.fill_train(loss.item())

    model.zero_grad() # zero the gradients
    loss.backward() # compute new gradients
    # torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value) 
    optimizer.step() # do an optimization step

    logger.fill_train(loss.item())

  for batch_X, batch_y in get_batches(X_test, y_test,
                                      batch_size=batch_size):

    # Compute the loss
    predictions = model(batch_X) # compute the predictions
    loss = loss_function(predictions, batch_y) # compute the loss

    logger.fill_test(loss.item())
  
  end_time = time.time()
  elapsed_time = end_time - start_time
  logger.finish_epoch()
  # print(optimizer.state_dict)
  #learning_rate=learning_rate*0.993

  
  
##########ACCURACY SCORE 
def get_test_predictions(model, batch_size=100):
  predictions_test = np.concatenate([
    model(batch_X).to('cpu').detach().numpy()
    for batch_X, batch_y in get_batches(X_test, y_test, batch_size)
  ], axis=0)
  return np.argmax(predictions_test, axis=1)

from sklearn.metrics import accuracy_score


'''
Kogelnik_funcT(lambda0[i],lambda_red[i],phi[i],Theta,n0,n1[i],d[i],alpha,alpha1,opt)
plt.figure(figsize=(11, 5))


plt.subplot(1, 2, 1)
plt.plot(Theta/1.0471975511965976*180/np.pi,pattern1[-1,:,1], label='pattern')
plt.xlabel('Angle')
plt.ylabel('y')
plt.legend('Theoric')

plt.subplot(1, 2, 2)
plt.plot(self.train_loss_epoch, label='pattern')
plt.legend()
plt.xlabel('Angle')
plt.ylabel('y')
plt.show('NN prediction');
'''
################convo
# class Reshape(torch.nn.Module):
#   def __init__(self, *shape):
#     super(Reshape, self).__init__()
#     self.shape = shape

#   def forward(self, x):
#     return x.reshape(*self.shape)

# Alternatively, you can save only the model
# torch.save(optimizer.state_dict(), 'model02L1statedict.pt')
torch.save(model, 'modelcego3hello1111cnv1dandn1andd9MSE.pt')



