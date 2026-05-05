# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 11:25:15 2024

@author: joans
"""

import numpy as np
import matplotlib.pyplot as plt

import pickle


def save_dict(dict0,filename):
    with open(filename+'.pickle','wb') as file:
        pickle.dump(dict0,file,pickle.HIGHEST_PROTOCOL)

def load_dict(filename):
    with open(filename+'.pickle','rb') as file:
        return pickle.load(file)



muestra = "JJ3D2" # La mostra que dona bons resultats
placa = muestra[:-1]; numero = int(muestra[-1])
medida = "scan"

fecha = "11_12"

""" 
Les dades s'importen des dels fitxers pickle
Dins d'estos fitxers, estan les dades experimentals preparades per a representar. 
Es carreguen com un diccionari.
"""
Data_pre = load_dict('pre-'+fecha) 
Data_post = load_dict('post-'+fecha) 
Data_532 = load_dict('532-'+fecha) 

Data = [Data_pre,Data_post,Data_532]

fig, ax = plt.subplots()

for i in range(len(Data)):
    A_plotear = Data[i]
    
    # Les dades d'angle (medida = scan) o temps (medida = reg)
    if i == 0:
        X, x0, x_aux = A_plotear[placa][medida+str(numero)]['X'] 
    else: 
        X, x0 = A_plotear[placa][medida+str(numero)]['X']
    
    # Intensitats en cada canal
    I1, I0 = A_plotear[placa][medida+str(numero)]['Y1'] 
    I2, I0 = A_plotear[placa][medida+str(numero)]['Y2']
    
    # Estil de representar
    estilet = A_plotear[placa][medida+str(numero)]['style']

    
    if medida=='scan': 
        Y_plot = 100*I1/I0
    else: 
        Y_plot = 100*I2/I0
    
    """Es representen les dades que són les que s'haurien d'ajustar"""
    X_plot = X+x0
    ax.plot(X_plot,Y_plot,**estilet) 



# Informació d'eixos i demés... 
if medida == 'reg':
    ax.set_xlabel('Exposure time (s)')
    ax.set_xlim(-0.5,30.5)
    ax.set_xticks(np.arange(0,30.1,2,dtype=int))
elif medida == 'scan':
    ax.set_xlabel('Reconstruction angle in air (º)')
    #ax.set_xlim(x0-4,x0+4)
    #ax.set_xticks(np.arange(x0-1.51,x0+1.51,.5))

ax.set_ylabel('Efficiency (%)') 
ax.set_ylim(-1,101) 
ax.set_yticks(np.arange(0,100.1,10,dtype=int))

ax.legend(loc='best',ncol=2,fontsize=8)
ax.grid()
ax.set_title(muestra)

plt.show()