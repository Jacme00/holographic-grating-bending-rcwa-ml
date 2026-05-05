# -*- coding: utf-8 -*-
"""
Created on Thu May 16 17:22:27 2024

@author: Jaume
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Mar 26 13:50:04 2024

@author: JAUMECOLOMINAMARTINE
"""


import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as si
from time import *
from sm_aux import *
import random

numiter=10
numpunts=80
# grating_which = ['bending', [0,0,0,0], np.linspace(0,d,400)]


def deg_to_rad(angle):
    return angle*np.pi/180


def Snell(theta,n1,n2):
  return np.arcsin(n1*np.sin(theta)/n2)


def coef_eps_bending(grating_type, n_eps, params_grating, W, z_plot):
    eps = np.zeros((2*n_eps+1,len(z_plot)), dtype=complex)
    modes_eps = np.arange(-n_eps,n_eps+0.1,1,dtype=int)
    Psi = W
    if grating_type == 'sin':
        n0, n1 = params_grating
        for i in range(len(eps)):
            order = modes_eps[i]
            if order == 0:
                eps[i,:] = n0**2
            elif order == 1 or order == -1:
                eps[i,:] = n0*n1*np.exp(1j*order*Psi) #*2 ?
    return eps


def plot_grating(coef_eps,params, d, nI, nII, grid, lims, param):
    '''
    1-D arrays) for a grating, whose parameters,
    alongside its Fourier coefficients (coef_eps), are given as:
    period (lambda_grating), slant angle (phi)
    
    The thickness (d) and the refractive indices of left (nI)
    and right (nII) media are also required.

    Axis limits are set to be a default value. Depending on your choice
    of d, x and z, visualization may not suit what it's expected (l.80-81).
    '''
    lambda_grating, phi = params
    z,x = grid

    
    n_tot = len(coef_eps); n_eps = int((n_tot-1)/2)
    modes_eps = np.arange(-n_eps,n_eps+0.1,1,dtype=int)

    # These indices correspond to the beggining and the end of the grating in the z-direction.
    i1 = np.abs(z).argmin(); i2 = np.abs(z-d).argmin()  
    
    eps_xz = np.zeros([len(x),len(z[i1:i2])],dtype=complex)
    n_xz = np.zeros((len(x),len(z)))
    '''
    Thanks to https://thepythoncodingbook.com/2022/05/28/numpy-meshgrid/
    '''
    Z = np.array([z[i1:i2]]); X = np.array([x]).T

    for m in range(n_tot): # ! #This is the inverse Fourier transform: gives the grating's profile in the real space
        order = modes_eps[m]
        eps_xz += coef_eps[m,:]*np.exp(1j*2*np.pi*order*X*np.sin(phi)/lambda_grating)*np.exp(1j*2*np.pi*order*Z*np.cos(phi)/lambda_grating)
        #INCLOURE ACÍ (DIMENSIONS) LA DEPÈNDENCIA DE COEF_EPS AMB Z
        
    # fig, ax = plt.subplots(1,2, gridspec_kw={'width_ratios': [3, 1]})
    
    # n_xz[:,:i1] = nI    
    # n_xz[:,i1:i2] = np.real(np.sqrt(eps_xz))
    # n_xz[:,i2:] = nII
    
    # p = ax[0].pcolormesh(z,x,n_xz,cmap='summer',vmin=1,vmax=1.6)
    # xlim, ylim = lims
    # xm, xM = xlim
    # ym, yM = ylim
    # ax[0].set_xlim(xm,xM) # The plot is restricted to be a square for proper visualization
    # ax[0].set_ylim(ym,yM) # It'd be better to ajust them dynamically
                 
    # # Grating vector plot as straight line (K_mod = K for realistic view)
    # K = 2*np.pi/lambda_grating
    # K_mod = 20*K

    # if phi != np.pi/2:
    #     x1 = (d-K_mod*np.cos(phi))/2
    #     x2 = (d+K_mod*np.cos(phi))/2

    #     y1 = (x1-d/2)*np.tan(phi)
    #     y2 = (x2-d/2)*np.tan(phi)
        
    #     #plt.plot([x1,x2],[y1,y2],'--',lw=2,c='tab:red')
    #     ax[0].arrow(x1,y1,x2-x1,y2-y1,head_length=.2,color='tab:red') #plt.plot([d/2,d/2+2*np.cos(phi)],[0,0+2*np.sin(phi)],lw=2,color='tab:blue')
    # ax[0].set_xlabel('z ($\\mu$ m)')
    # ax[0].set_ylabel('x ($\\mu$ m)')
    # cbar = fig.colorbar(p,ax=ax[0],ticks=[nI,nII])
    # cbar.ax.set_yticklabels(['$n_I$', '$n_{II}$'])  # vertically oriented colorbar
    
    # i_d = np.abs(z_plot-d).argmin()
    # for i1 in [400,600,800]:
    #     ax[1].plot(x,n_xz[:,i1],label='$z_0/d$ = {:.2f}'.format(z_plot[i1]/z_plot[i_d]),lw=0.5)
    #     ax[0].plot([z_plot[i1],z_plot[i1]],[np.min(x),np.max(x)],'--',alpha=0.5)
    # ax[1].set_ylim(1.5-2*n1,1.5+2*n1)
    
    # ax[1].set_xlabel('$x (\\mu m)$')
    # ax[1].set_ylabel('$n (x;z_0)$')
    # ax[1].legend(loc='best')
    
    # fig.suptitle(param)
    # fig.tight_layout() 




#%%
def Registro2(lambda0,theta_ref,theta_obj,n0,opt):
  
  beta = 2*np.pi*n0/lambda0
  
  #Lineas/mm
  theta2_ref = Snell(theta_ref,1,n0)
  theta2_obj = Snell(theta_obj,1,n0)
  if opt == 'T':
      delta = theta2_ref-theta2_obj
  elif opt == 'R':
      delta = np.pi - (np.abs(theta2_ref)+np.abs(theta2_obj)) #|ar| només en unes condiciones
  K = 2*beta*np.sin(delta/2)
  lambda_red = 2*np.pi/K
  ## print("El periodo espacial de la red es", np.round(1/lambda_red/1e-3,2), "líneas/mm")

  #Phi: Ángulo de las franjas  
  if opt == 'T':
      phi = np.arctan((np.sin(theta2_obj)-np.sin(theta2_ref))/(np.cos(theta2_obj)-np.cos(theta2_ref)))
  elif opt == 'R':
      phi = np.arctan((np.sin(theta2_obj)-np.sin(np.pi+theta2_ref))/(np.cos(theta2_obj)-np.cos(np.pi+theta2_ref)))
  #if phi<0:
   # phi = np.pi+phi
  ## print("Las franjas de interferencia forman un ángulo de "+str(np.round(phi*180/np.pi,2))+"º")

  return [lambda_red,phi]


#%%

def Matrix_EDOsyst_1storder(z, n_max, grating, incidence, kz_opt):
    '''
    ...
    -n_max sets the maximum mode to be considered. That provides a
    total of 2*n_max+1 waves, the harmonic modes*
    -grating should contain the arguments as the function 'plot_grating'
    takes them. (Ex: (coefs_eps,[lambda_grating, phi], d, nI, nII), w/o grid)
    -incidence collects the wavelength, the angle of incidence (rad) in air,
    and the average refractive index of the grating
    '''

    
    n_waves = 2*n_max+1
    modes = np.linspace(-n_max,n_max,n_waves,dtype=int) # modes goes from -n_max to n_max

    coefs_eps0, params_gratings, d, nI, nII = grating
    
    i_z = np.abs(z0_Array-z).argmin()
    coefs_eps = coefs_eps0[:,i_z]
    
    
    n_eps = int((len(coefs_eps)-1)/2)
    lambda_grating, phi = params_gratings

    lambda0, theta, n0 = incidence
    theta2 = Snell(theta,1,n0)

    # 
    K = 2*np.pi/lambda_grating
    k0 = 2*np.pi/lambda0
    beta = k0*n0
    
    # The components of the diffracted vectors
    sigma_z = np.zeros(n_waves,dtype=complex) 
    sigma_x = np.zeros(n_waves,dtype=complex)
        
    rho_x = k0*nI*np.sin(theta) #0th-order
    K_x = K*np.sin(phi)
            
    rho_z = k0*n0*np.cos(theta2) #Floquet
    K_z = K*np.cos(phi)
    
    sigma_x = rho_x-modes*K_x #Every order
    sigma_z = rho_z-modes*K_z



    kx = sigma_x  
    kz = np.zeros(n_waves,dtype=complex)
    if kz_opt == 'Floquet':
        kz = sigma_z
        
    elif kz_opt == 'beta-value':
        #kz = np.sqrt(beta**2-kx**2) #!
        for i in range(n_waves):
            if beta**2-kx[i]**2>=0:
                kz[i] = np.sqrt(beta**2-kx[i]**2) 
            else:
                kz[i] = 1j*np.sqrt(-beta**2+kx[i]**2) #ondas evanescentes.. en el medio?
                
    elif kz_opt == 'none':
        kz = 0*sigma_z
    
    
    # These are the submatrices used to build the general matrix.
    Kx2 = np.zeros([n_waves, n_waves], dtype=complex)
    KzM = np.zeros([n_waves, n_waves], dtype=complex)
    E = np.zeros([n_waves, n_waves], dtype=complex)
    
    indexs_diag = np.linspace(0,n_waves-1,n_waves,dtype=int)
    
    Kx2[indexs_diag,indexs_diag] = kx**2 #np.diag(kx**2,0) ?
    KzM[indexs_diag,indexs_diag] = kz
    
    for i in range(len(E)):
        for j in range(len(E[0])):
            if np.abs(i-j) <= n_max:
                E[i,j]=coefs_eps[i-j+n_eps] #Toeplitz


    
    M = np.zeros([2*n_waves, 2*n_waves], dtype=complex)
    
    M[:n_waves,:n_waves] = 1j*KzM
    M[n_waves:2*n_waves,:n_waves] = Kx2/k0-k0*E
    
    M[:n_waves,n_waves:2*n_waves] = k0*np.identity(n_waves)
    M[n_waves:2*n_waves,n_waves:2*n_waves] = 1j*KzM
    return M

def fun(z,Y,n_max,grating,incidence):
    M = Matrix_EDOsyst_1storder(z, n_max, grating, incidence, 'Floquet') 
    return np.dot(M,Y)


# Load the entire model (including architecture) from the saved file
model = torch.load('modelcego3gay1111cnv1dhey2.pt')
model.eval()  # Set the model to evaluation mode
model1 = torch.load('modelcego3gay1FNN3p9.pt')
model1.eval()  # Set the model to evaluation mode


thetas = np.load('bateriathetas11.npy')
pattern1 = np.load('pattern20kgay11.npy')
# pattern1=pattern1[:, ::2]
# thetas=thetas[ ::2]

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



nump=pattern1.shape[1]
num=pattern3.shape[0]

param=np.zeros((num, 3))

X_train=(pattern1[:17000,:])
y_train=features2[:17000]
X_test=(pattern1[17000:18000,:])
y_test=features2[17000:18000]


def preprocess_data(X, y):
  X_preprocessed = torch.reshape(torch.from_numpy(X).type(torch.float32), (-1, nump))
  y_preprocessed = torch.reshape(torch.from_numpy(y).type(torch.float32), (-1, 3))
  return X_preprocessed, y_preprocessed


#%% SIM A


resultatnn=np.zeros((numiter, numpunts))
resultatnn1=np.zeros((numiter, numpunts))
resultatver=np.zeros((numiter, numpunts))


parametressnn=np.zeros((numiter, 5))
parametressnn1=np.zeros((numiter, 5))
parametressver=np.zeros((numiter,5))

parametress = np.load('features20kgay11.npy')
polinomiver=[0,0,0]
polinominn=[0,0,0]
polinominn1=[0,0,0]
for ss in range(numiter):
    
    ss=ss
    xex,yey=preprocess_data(X_test[ss],y_test[ss])
    # polinomi[0]=parametress[ss,0]
    # polinomi[1]=parametress[ss,1]
    # polinomi[2]=parametress[ss,2]
    # yey.detach().numpy()
    polinomiver[0]=yey.detach().numpy()[0][0]
    polinomiver[1]=yey.detach().numpy()[0][1]
    polinomiver[2]=yey.detach().numpy()[0][2]
    
    polinominn[0]=model(xex).detach().numpy()[0][0]
    polinominn[1]=model(xex).detach().numpy()[0][1]
    polinominn[2]=model(xex).detach().numpy()[0][2]
    
    polinominn1[0]=model1(xex).detach().numpy()[0][0]
    polinominn1[1]=model1(xex).detach().numpy()[0][1]
    polinominn1[2]=model1(xex).detach().numpy()[0][2]
    
    print(ss)
    d = parametress[ss+17000,3]
    n1 = parametress[ss+17000,5]
    # thetar = Snell(random.uniform(10.95, 17.45)*np.pi/180,1.63,1)
    
    thetar = 15*np.pi/180
    thetao = -thetar+1e-5

    lambda0 = 0.633
    n0 = 1.63

    l,p = Registro2(lambda0,thetar,thetao,n0,'T')
    print(l)
    #%%
    n_max = 1 # Maximum order to be considered
    N = 2*n_max+1 # Number of waves that are retained in Fourier expansion of the field inside the modulated region

    # Line frequency and slant angle of the grating
    # lambda_g = 0.83
    # phi = deg_to_rad(90)
    lambda_g,phi = Registro2(lambda0,thetar,thetao,n0,'T')
    K = 2*np.pi/lambda_g

    opt_indices = 'ana'
    n_air = 1
    n0 = 1.63
    if opt_indices == 'nnn': 
        nI = nII = n0 
    elif opt_indices == 'ana': 
        nI = nII = n_air


    #What if there is a binary grating. Is theta2 well-defined?

    # Refractive index modulation and grating depth




    plt.close('all')
    z_plot = np.linspace(-10, 50, 2000)
    z0_Array = np.linspace(0,d,400)
    # Fourier coefficients of the relative permitivity
    #for W in [0,np.pi/2,np.pi]:
    for a2 in [0]:    
        Ws = np.zeros(400)
        #Ws[:] = W
        for i in range(len(Ws)):
            t = i/len(Ws)
            Ws[i] += K*a2*t
        
        

        coefs = coef_eps_bending('sin', 20, [n0,n1], Ws, z0_Array)
        
        grating_type='sin'
        eps = np.zeros((2*20+1,len(z0_Array)), dtype=complex)
        modes_eps = np.arange(-20,20+0.1,1,dtype=int)
        Psi = Ws
        if grating_type == 'sin':
            for i in range(len(eps)):
                order = modes_eps[i]
                if order == 0:
                    eps[i,:] = n0**2
                elif order == 1 or order == -1:
                    eps[i,:] = n0*n1*np.exp(1j*order*Psi) #*2 ?
        
    
        grating = [coefs, [lambda_g, phi], d, nI, nII]
        if a2 == 0: 
            grating0 = [coefs, [lambda_g, phi], d, nI, nII] # Copia?
        else:
            grating1 = [coefs, [lambda_g, phi], d, nI, nII]


    #M = Matrix_EDOsyst_1storder(n_max, grating, incidence, 'Floquet')

    # Reconstruction parameters
    lambda0 = 0.633
    thetas = Snell(deg_to_rad(np.linspace(-10,60,numpunts)),1,nI)


    z0 = np.linspace(d,0,40)   #Points where the solution is seeked*
    z0_Array = np.linspace(0,d,500)
    
    sims = ['A']
    a2 = [0]#,0.25,0.5,0.75,1,1.5]
    # polinomi=[random.random()-0.5,random.random()-0.5,random.random()-0.5]
    DE_rnn = []; DE_tnn = []
    DE_rnn1 = []; DE_tnn1 = []
    DE_rver = []; DE_tver = []
    for index in range(len(sims)):
        sim = sims[index]
        print(sim)
    
        DE_rnn.append(np.zeros((N,len(thetas))))
        DE_tnn.append(np.zeros((N,len(thetas))))
        DE_rnn1.append(np.zeros((N,len(thetas))))
        DE_tnn1.append(np.zeros((N,len(thetas))))
        DE_rver.append(np.zeros((N,len(thetas))))
        DE_tver.append(np.zeros((N,len(thetas))))
        
        
        Ws = np.zeros(500)
        Wsver = np.zeros(500)
        Wsnn = np.zeros(500)
        Wsnn1 = np.zeros(500)
        
        for i in range(len(Ws)):
            l = i/len(Ws)
    
            if sim == 'A':
                Wsver[i] += K*(polinomiver[0]*l+polinomiver[1]*l**2+polinomiver[2]*l**3)
                Wsnn[i] += K*(polinominn[0]*l+polinominn[1]*l**2+polinominn[2]*l**3)
                Wsnn1[i] += K*(polinominn1[0]*l+polinominn1[1]*l**2+polinominn1[2]*l**3)

                
        coefsver = coef_eps_bending('sin', 20, [n0,n1], Wsver, z0_Array)
        gratingver = [coefsver, [lambda_g, phi], d, nI, nII]
        
        coefsnn = coef_eps_bending('sin', 20, [n0,n1], Wsnn, z0_Array)
        gratingnn = [coefsnn, [lambda_g, phi], d, nI, nII]
        coefsnn1 = coef_eps_bending('sin', 20, [n0,n1], Wsnn1, z0_Array)
        gratingnn1 = [coefsnn1, [lambda_g, phi], d, nI, nII]
    
    
        for ii in range(len(thetas)):
            if ii==0: print('For the first step:')
            t0 = time()
            #print(ii)
            theta = thetas[ii]   
            incidence = [lambda0, theta, n0]
            
            
            
            dim = 2*N # Shape of the vector containing both Sy and Ux
            
            p = 0 #-n_max, ..., n_max
            
            Synn = []; Uxnn = []; z_solvnn = []
            Synn1 = []; Uxnn1 = []; z_solvnn1 = []
            Syver = []; Uxver = []; z_solvver = []
            
            modes = np.linspace(-n_max,n_max,N,dtype=int)
            
            K = 2*np.pi/lambda_g
            k0 = 2*np.pi*n0/lambda0
            
            K_x = K*np.sin(phi)
            kx = k0*nI*np.sin(theta) - modes*K_x
            
            kzI = np.zeros(len(modes),dtype=complex) 
            kzII = np.zeros(len(modes),dtype=complex) 
            
            for i in range(len(modes)):
                if nI**2-(kx[i]/k0)**2>=0:
                    kzI[i] = k0*np.sqrt(nI**2-(kx[i]/k0)**2)
                else:
                    kzI[i] = -1j*k0*np.sqrt(-nI**2+(kx[i]/k0)**2)
                        
            
                if nII**2-(kx[i]/k0)**2>=0:
                    kzII[i] = k0*np.sqrt(nII**2-(kx[i]/k0)**2)
                else:
                    kzII[i] = -1j*k0*np.sqrt(-nII**2+(kx[i]/k0)**2)
                    
            
            t1 = time()-t0
            if ii==0: print('-Everything set in {:.4f} s'.format(t1))
                    
                    
                  
            for p in modes:
                #if ii==0: print(p)
                Y0 = np.zeros(dim,dtype=complex) # This is the initial condition vector, @z=d
            
                i_p = p+n_max
                Y0[i_p] = 1 # Initial condition for S_y^p
                Y0[i_p+N] = -1j*kzII[i_p]/k0 # Initial condition for U_x^p
            
                solver = si.solve_ivp(fun, [d, 0], Y0, t_eval=z0, args=[n_max, gratingver, incidence]) #[d, 0] to be Y0 = Y(d)?
                solnn = si.solve_ivp(fun, [d, 0], Y0, t_eval=z0, args=[n_max, gratingnn, incidence]) 
                solnn1 = si.solve_ivp(fun, [d, 0], Y0, t_eval=z0, args=[n_max, gratingnn1, incidence]) 
                #sol1 = si.solve_ivp(fun, [0, d], Y0)
                
                z_solvver.append(solver.t)
                z_solvnn.append(solnn.t)
                z_solvnn1.append(solnn1.t)
                
                Syver.append(solver.y[:N])
                Uxver.append(solver.y[N:])
                
                Synn.append(solnn.y[:N])
                Uxnn.append(solnn.y[N:])
                
                Synn1.append(solnn1.y[:N])
                Uxnn1.append(solnn1.y[N:])
            
        
            t2 = time()-t0
            if ii==0: print('-Every particular solution is obtained, which added up to {:.4f} s'.format(t2-t1))
            
            M_aver = np.zeros((N,N),dtype=complex) # Matrix to solve for the coefficients a
            M_ann = np.zeros((N,N),dtype=complex) # Matrix to solve for the coefficients a
            M_ann1 = np.zeros((N,N),dtype=complex) # Matrix to solve for the coefficients a
            for i in range(N):
                for p in range(N):
                    M_ann[i,p] = kzI[i]*Synn[p][i][-1]+1j*k0*Uxnn[p][i][-1]
                    M_ann1[i,p] = kzI[i]*Synn1[p][i][-1]+1j*k0*Uxnn1[p][i][-1]
                    M_aver[i,p] = kzI[i]*Syver[p][i][-1]+1j*k0*Uxver[p][i][-1]
                    
            b = np.zeros(N,dtype=complex) #Independent vector term
            b[n_max] = 2*kzI[n_max]
            
            aver = np.linalg.solve(M_aver,b) 
            ann = np.linalg.solve(M_ann,b) 
            ann1 = np.linalg.solve(M_ann1,b) 
            
            
            t3 = time()-t0
            if ii==0: print('-{:.4f} s for the linear combination coefficients'.format(t3-t2))
            
            Sver = np.zeros(N,dtype=complex)
            Snn = np.zeros(N,dtype=complex)
            Snn1 = np.zeros(N,dtype=complex)
            
            coefRnn = np.zeros(N,dtype=complex) #(17a)
            coefRnn1 = np.zeros(N,dtype=complex) #(17a)
            coefRver = np.zeros(N,dtype=complex) #(17a)
            for i in range(N):
                for j in range(N):
                    Sver[j] = Syver[j][i][-1] #Sy^{(i)}(0;p), with p = j + n_max
                    Snn[j] = Synn[j][i][-1] #Sy^{(i)}(0;p), with p = j + n_max
                    Snn1[j] = Synn1[j][i][-1] #Sy^{(i)}(0;p), with p = j + n_max
                coefRver[i] = np.sum(Sver*aver)
                coefRnn[i] = np.sum(Snn*ann)
                coefRnn1[i] = np.sum(Snn1*ann1)
            coefRver[n_max] -= 1
            coefRnn[n_max] -= 1
            coefRnn1[n_max] -= 1

            coefTver = aver
            coefTnn = ann
            coefTnn1 = ann1
        
            DE_rnn[index][:,ii] = np.abs(coefRnn)**2*np.real(kzI/k0/nI/np.cos(theta))
            DE_tnn[index][:,ii] = np.abs(coefTnn)**2*np.real(kzII/k0/nI/np.cos(theta))
            
            DE_rnn1[index][:,ii] = np.abs(coefRnn1)**2*np.real(kzI/k0/nI/np.cos(theta))
            DE_tnn1[index][:,ii] = np.abs(coefTnn1)**2*np.real(kzII/k0/nI/np.cos(theta))
            
            DE_rver[index][:,ii] = np.abs(coefRver)**2*np.real(kzI/k0/nI/np.cos(theta))
            DE_tver[index][:,ii] = np.abs(coefTver)**2*np.real(kzII/k0/nI/np.cos(theta))
    
        #print(eficiencia)
        
        
        
            Sy_CLnn = []
            Sy_CLnn1 = []
            Sy_CLver = []
            for i in range(N): # For each mode
                auxver = np.zeros(len(z0),dtype=complex)
                auxnn = np.zeros(len(z0),dtype=complex)
                auxnn1 = np.zeros(len(z0),dtype=complex)
                
                for p_index in range(N): # For each particular solution
                    p = p_index - n_max
                    Sy_z_pnn = Synn[p_index][i]
                    Sy_z_pnn1 = Synn1[p_index][i]
                    Sy_z_pver = Syver[p_index][i]
                    
                    auxnn += Sy_z_pnn*ann[p_index] # Every term of the linear combination
                    auxnn1 += Sy_z_pnn1*ann1[p_index]
                    auxver += Sy_z_pver*aver[p_index]
                Sy_CLnn.append(auxnn)
                Sy_CLnn1.append(auxnn1)
                Sy_CLver.append(auxver)
            
            t4 = time()-t0
            if ii == 0: print('-Last steps in {:.4f} s'.format(t4-t3))
            
            print(str(ii)+'/'+str(len(thetas))+': {:.2f}s'.format(t4))
            index1 = 0
            n_chosen1=-3
            resultatnn[ss,:]=DE_tnn[index1][n_chosen1,:]
            resultatver[ss,:]=DE_tver[index1][n_chosen1,:]
            parametressnn[ss,0]=polinominn[0]
            parametressnn[ss,1]=polinominn[1]
            parametressnn[ss,2]=polinominn[2]
            parametressnn[ss,3]=d
            parametressnn[ss,4]=n0
            
            resultatnn1[ss,:]=DE_tnn1[index1][n_chosen1,:]
            resultatver[ss,:]=DE_tver[index1][n_chosen1,:]
            parametressnn1[ss,0]=polinominn1[0]
            parametressnn1[ss,1]=polinominn1[1]
            parametressnn1[ss,2]=polinominn1[2]
            parametressnn1[ss,3]=d
            parametressnn1[ss,4]=n0
            
            parametressver[ss,0]=polinomiver[0]
            parametressver[ss,1]=polinomiver[1]
            parametressver[ss,2]=polinomiver[2]
            parametressver[ss,3]=d
            parametressver[ss,4]=n0
            

            
            
np.save('resultatnn.npy', resultatnn)
np.save('resultatnn1.npy', resultatnn1)
np.save('resultatver.npy', resultatver)
np.save('parametressver.npy', parametressver)
np.save('parametressnn.npy', parametressnn)
np.save('parametressnn1.npy', parametressnn1)


#%%

