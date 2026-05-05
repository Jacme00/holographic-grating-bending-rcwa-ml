#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 23 11:36:47 2023

@author: joan
"""
import numpy as np
import matplotlib.pyplot as plt
from time import *





def deg_to_rad(angle):
    return angle*np.pi/180


def Snell(theta,n1,n2):
  return np.arcsin(n1*np.sin(theta)/n2)


def Kogelnik_funcT(lambda0,lambda_red,phi,Theta,n0,n1,d,alpha,alpha1,opt):
  Theta2 = Snell(Theta,1,n0)

  K = 2*np.pi/lambda_red
  beta = 2*np.pi*n0/lambda0

  cR = np.cos(Theta2)
  cS = np.cos(Theta2)-K/beta*np.cos(phi)
    
  dephasing = K*(np.cos(Theta2-phi)-K/2/beta) 
  xi = d/2*(alpha*(1/cR-1/cS)-1j*dephasing/cS)

  coupling = np.pi*n1/lambda0-1j*alpha1/2
  nu = coupling*d/np.sqrt(cR*cS)

  #S = -1j*np.sqrt(cR/cS)*np.exp(xi-alpha*d/cR)*np.sin(np.sqrt(nu**2-xi**2))/np.sqrt(1-xi**2/nu**2)


  g1 = -(alpha/cR+alpha/cS+1j*dephasing/cS)/2 + np.sqrt((alpha/cR-alpha/cS-1j*dephasing/cS)**2-4*coupling**2/cR/cS)/2
  g2 = -(alpha/cR+alpha/cS+1j*dephasing/cS)/2 - np.sqrt((alpha/cR-alpha/cS-1j*dephasing/cS)**2-4*coupling**2/cR/cS)/2 #(30)

  if opt == 'DE':
    S_kog = 1j*coupling/cS/(g1-g2)*(np.exp(g2*d)-np.exp(g1*d)) #(34)
    DE = np.abs(cS)/cR*np.abs(S_kog)**2 #(40)
    return DE

  elif opt == 'TE':
    R_kog = coupling**2/cS/(g1-g2)*(np.exp(g2*d)/(cR*g2+alpha)-np.exp(g1*d)/(cR*g1+alpha))
    TE = np.abs(R_kog)**2
    return TE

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

def coef_eps_Fourier(grating_type, n_eps, params_grating):
    '''
    If the grating is sinusoidal, params_grating should contain n0 and n1
    Elif the grating is binary, it should contain nH, nL AND the duty cycle (f)

    n_eps is the maximum mode to be considered.
    (Ex: for sinusoidal gratings, setting n_eps = 1 provides every coeficient, up to 2*n_eps+1 (3), needed to perfectly describe
    the index modulation's profile)
    '''
# Here are the coefficients of the grating's Fourier transform
    eps = np.zeros(2*n_eps+1, dtype=complex)
    modes_eps = np.arange(-n_eps,n_eps+0.1,1,dtype=int)

    if grating_type == 'binary':
        nL, nH, f = params_grating
        for i in range(len(eps)):
            order = modes_eps[i]
            if order == 0:
                eps[i] = nH**2*f+nL**2*(1-f)
            else:
                eps[i] = (nH**2-nL**2)*np.sin(np.pi*order*f)/np.pi/order
                
    elif grating_type == 'sin':
        n0, n1 = params_grating
        for i in range(len(eps)):
            order = modes_eps[i]
            if order == 0:
                eps[i] = n0**2
            elif order == 1 or order == -1:
                eps[i] = n0*n1 #*2 ?
    
    elif grating_type == 'sin-mod':
        n0, n1 = params_grating
        for i in range(len(eps)):
            order = modes_eps[i]
            if order == 0:
                eps[i] = n0**2+n1**2/2
            elif order == 1 or order == -1:
                eps[i] = n0*n1 #*2 ?
            elif order == 2 or order == -2:
                eps[i] = n1**2/4
    return eps

def plot_grating(coef_eps,params, d, nI, nII, grid, lims):
    '''
    This function plots the z-x refractive index's profile (z and x should be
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
        eps_xz += coef_eps[m]*np.exp(1j*2*np.pi*order*X*np.sin(phi)/lambda_grating)*np.exp(1j*2*np.pi*order*Z*np.cos(phi)/lambda_grating)

    n_xz[:,:i1] = nI    
    n_xz[:,i1:i2] = np.real(np.sqrt(eps_xz))
    n_xz[:,i2:] = nII
    
    plt.pcolormesh(z,x,n_xz,cmap='summer')
    xlim, ylim = lims
    xm, xM = xlim
    ym, yM = ylim
    plt.xlim(xm,xM) # The plot is restricted to be a square for proper visualization
    plt.ylim(ym,yM) # It'd be better to ajust them dynamically
                 
    # Grating vector plot as straight line (K_mod = K for realistic view)
    K = 2*np.pi/lambda_grating
    K_mod = 20*K

    if phi != np.pi/2:
        x1 = (d-K_mod*np.cos(phi))/2
        x2 = (d+K_mod*np.cos(phi))/2

        y1 = (x1-d/2)*np.tan(phi)
        y2 = (x2-d/2)*np.tan(phi)
        
        #plt.plot([x1,x2],[y1,y2],'--',lw=2,c='tab:red')
        plt.arrow(x1,y1,x2-x1,y2-y1,head_length=.2,color='tab:red') #plt.plot([d/2,d/2+2*np.cos(phi)],[0,0+2*np.sin(phi)],lw=2,color='tab:blue')
    plt.xlabel('z ($\\mu$ m)')
    plt.ylabel('x ($\\mu$ m)')
    cbar = plt.colorbar(ticks=[nI,nII])
    cbar.ax.set_yticklabels(['$n_I$', '$n_{II}$'])  # vertically oriented colorbar


    plt.show()


def Matrix_EDOsyst_1storder(n_max, grating, incidence,kz_opt):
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

    coefs_eps, params_gratings, d, nI, nII = grating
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





















def RCWA2(n_max, grating, incidence,kz_opt):
    '''
    ...
    -n_max sets the maximum mode to be considered. That provides a
    total of 2*n_max+1 waves, the harmonic modes*
    -grating should contain the arguments as the function 'plot_grating'
    takes them. (Ex: (coefs_eps,[lambda_grating, phi], d, nI, nII), w/o grid)
    -incidence collects the wavelength, the angle of incidence (rad) in air,
    and the average refractive index of the grating
    '''
    t0 = time()
    
    n_waves = 2*n_max+1
    modes = np.linspace(-n_max,n_max,n_waves,dtype=int) # modes goes from -n_max to n_max

    coefs_eps, params_gratings, d, nI, nII = grating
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
    
    #From now on, only symmetric gratings, so phi = np.pi/2 is assumed
    rho_x = k0*nI*np.sin(theta)
    K_x = K*np.sin(phi)
            
    rho_z = k0*n0*np.cos(theta2) #Floquet
    K_z = K*np.cos(phi)
    
    sigma_x = rho_x-modes*K_x    
    sigma_z = rho_z-modes*K_z
    # for i in range(n_waves):
    #     m = modes[i]
    #     sigma_x[i] = rho_x-m*K_x
    #     sigma_z[i] = rho_z-m*K_z   

    '''
    Here, we switch to our own notation, based on (Moharam, 1981),
    seeking to include slanted gratings
    '''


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
    
    Kx2 = np.zeros([n_waves, n_waves], dtype=complex)
    KzM = np.zeros([n_waves, n_waves], dtype=complex)
    E = np.zeros([n_waves, n_waves], dtype=complex)
    
    indexs_diag = np.linspace(0,n_waves-1,n_waves,dtype=int)
    
    Kx2[indexs_diag,indexs_diag] = kx**2 #np.diag(kx**2,0)
    KzM[indexs_diag,indexs_diag] = kz
    
    for i in range(len(E)):
        for j in range(len(E[0])):
            if np.abs(i-j) <= n_max:
                E[i,j]=coefs_eps[i-j+n_eps]


    '''
    The system is different. Now, A is a 2n_waves x 2n_waves matrix
    '''
    A = np.zeros([2*n_waves, 2*n_waves], dtype=complex)
    
    A[:n_waves,:n_waves] = 1j*KzM
    A[n_waves:2*n_waves,:n_waves] = Kx2/k0-k0*E
    
    A[:n_waves,n_waves:2*n_waves] = k0*np.identity(n_waves)
    A[n_waves:2*n_waves,n_waves:2*n_waves] = 1j*KzM
    
    t1 = time()
    
    q,w = np.linalg.eig(A)
    len_q = len(q)
    
    t2 = time()
    
    '''
    We need to match the fields at the boundaries to compute the coefficients
    c_k in (20b)
    ''' 

    kzI = np.zeros(len(kx),dtype=complex) 
    kzII = np.zeros(len(kx),dtype=complex) 
    ##Does the following loop work with
    ##kzL = k0*np.sqrt(nL**2-(kx/k0)**2) ?? (L=I,II)
    
    for i in range(len(kx)):
        if nI**2-(kx[i]/k0)**2>=0:
            kzI[i] = k0*np.sqrt(nI**2-(kx[i]/k0)**2)
        else:
            kzI[i] = -1j*k0*np.sqrt(-nI**2+(kx[i]/k0)**2)
                

        if nII**2-(kx[i]/k0)**2>=0:
            kzII[i] = k0*np.sqrt(nII**2-(kx[i]/k0)**2)
        else:
            kzII[i] = -1j*k0*np.sqrt(-nII**2+(kx[i]/k0)**2)

    
    A_R = np.zeros((n_waves,2*n_waves), dtype=complex)
    A_T = np.zeros((n_waves,2*n_waves), dtype=complex)
    b = np.zeros(2*n_waves, dtype=complex)
    
    for i in range(n_waves):
        # for j in range(2*n_waves):
        #     A_R[i,j] = -1j*kzI[i]*w[i,j]/k0+w[i+n_waves,j]
        #     A_T[i,j] = (1j*kzII[i]*w[i,j]/k0+w[i+n_waves,j])*np.exp(q[j]*d)
        A_R[i,:] = -1j*kzI[i]*w[i,:]/k0+w[i+n_waves,:]
        A_T[i,:] = (1j*kzII[i]*w[i,:]/k0+w[i+n_waves,:])*np.exp(q*d)
    
    
    b[n_max] = -2*1j*kzI[n_max]/k0
    
    A_c = np.zeros((2*n_waves,2*n_waves), dtype=complex)
    A_c[:n_waves,:] = A_R
    A_c[n_waves:,:] = A_T
    
    
    
    c = np.dot(np.linalg.inv(A_c),b)
    
    t3 = time()
    

    R = w[:n_waves,:].dot(c) #(17a)
    R[n_max] -= 1
    
    R2 = np.zeros(n_waves,dtype=complex)
    for i in range(n_waves):
        R2[i] = -1j*k0/kzI[i]*w[i+n_waves,:].dot(c)
    R2[n_max] += 1
    
   
    qkc = c*np.exp(q*d)
    Ts = np.zeros(n_waves, dtype = complex)
    for i in range(n_waves): # Se puede reducir aún más?
        #for k in range(2*n_waves):
          #   Ts[i] += c[k]*w[i,k]*np.exp(q[k]*d) #(18a)
        Ts[i] = np.sum(c*w[i,:]*np.exp(q*d))
    
    T = np.exp(-1j*kz*d)*Ts
    
    DE_r = np.abs(R)**2*np.real(kzI/k0/nI/np.cos(theta))
    DE_t = np.abs(T)**2*np.real(kzII/k0/nI/np.cos(theta))
    
    t4 = time()
    
    times = [t1-t0,t2-t1,t3-t2,t4-t3]

    return DE_r, DE_t, times


















def RCWA_sol(n_max, grating, incidence,kz_opt,z_plot):
    '''
    ...
    -n_max sets the maximum mode to be considered. That provides a
    total of 2*n_max+1 waves, the harmonic modes*
    -grating should contain the arguments as the function 'plot_grating'
    takes them. (Ex: (coefs_eps,[lambda_grating, phi], d, nI, nII), w/o grid)
    -incidence collects the wavelength, the angle of incidence (rad) in air,
    and the average refractive index of the grating
    '''
    t0 = time()
    
    n_waves = 2*n_max+1
    modes = np.linspace(-n_max,n_max,n_waves,dtype=int) # modes goes from -n_max to n_max

    coefs_eps, params_gratings, d, nI, nII = grating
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
    
    #From now on, only symmetric gratings, so phi = np.pi/2 is assumed
    rho_x = k0*nI*np.sin(theta)
    K_x = K*np.sin(phi)
            
    rho_z = k0*n0*np.cos(theta2) #Floquet
    K_z = K*np.cos(phi)
    
    sigma_x = rho_x-modes*K_x    
    sigma_z = rho_z-modes*K_z
    # for i in range(n_waves):
    #     m = modes[i]
    #     sigma_x[i] = rho_x-m*K_x
    #     sigma_z[i] = rho_z-m*K_z   

    '''
    Here, we switch to our own notation, based on (Moharam, 1981),
    seeking to include slanted gratings
    '''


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
    
    Kx2 = np.zeros([n_waves, n_waves], dtype=complex)
    KzM = np.zeros([n_waves, n_waves], dtype=complex)
    E = np.zeros([n_waves, n_waves], dtype=complex)
    
    indexs_diag = np.linspace(0,n_waves-1,n_waves,dtype=int)
    
    Kx2[indexs_diag,indexs_diag] = kx**2 #np.diag(kx**2,0)
    KzM[indexs_diag,indexs_diag] = kz
    
    for i in range(len(E)):
        for j in range(len(E[0])):
            if np.abs(i-j) <= n_max:
                E[i,j]=coefs_eps[i-j+n_eps]


    '''
    The system is different. Now, A is a 2n_waves x 2n_waves matrix
    '''
    # A = np.zeros([2*n_waves, 2*n_waves], dtype=complex)
    
    # A[:n_waves,:n_waves] = 1j*KzM
    # A[n_waves:2*n_waves,:n_waves] = Kx2/k0-k0*E
    
    # A[:n_waves,n_waves:2*n_waves] = k0*np.identity(n_waves)
    # A[n_waves:2*n_waves,n_waves:2*n_waves] = 1j*KzM
    A = Matrix_EDOsyst_1storder(n_max, grating, incidence, 'Floquet')
    
    
    t1 = time()
    
    q,w = np.linalg.eig(A)
    len_q = len(q)
    
    t2 = time()
    
    '''
    We need to match the fields at the boundaries to compute the coefficients
    c_k in (20b)
    ''' 

    kzI = np.zeros(len(kx),dtype=complex) 
    kzII = np.zeros(len(kx),dtype=complex) 
    ##Does the following loop work with
    ##kzL = k0*np.sqrt(nL**2-(kx/k0)**2) ?? (L=I,II)
    
    for i in range(len(kx)):
        if nI**2-(kx[i]/k0)**2>=0:
            kzI[i] = k0*np.sqrt(nI**2-(kx[i]/k0)**2)
        else:
            kzI[i] = -1j*k0*np.sqrt(-nI**2+(kx[i]/k0)**2)
                

        if nII**2-(kx[i]/k0)**2>=0:
            kzII[i] = k0*np.sqrt(nII**2-(kx[i]/k0)**2)
        else:
            kzII[i] = -1j*k0*np.sqrt(-nII**2+(kx[i]/k0)**2)

    
    A_R = np.zeros((n_waves,2*n_waves), dtype=complex)
    A_T = np.zeros((n_waves,2*n_waves), dtype=complex)
    b = np.zeros(2*n_waves, dtype=complex)
    
    for i in range(n_waves):
        # for j in range(2*n_waves):
        #     A_R[i,j] = -1j*kzI[i]*w[i,j]/k0+w[i+n_waves,j]
        #     A_T[i,j] = (1j*kzII[i]*w[i,j]/k0+w[i+n_waves,j])*np.exp(q[j]*d)
        A_R[i,:] = -1j*kzI[i]*w[i,:]/k0+w[i+n_waves,:]
        A_T[i,:] = (1j*kzII[i]*w[i,:]/k0+w[i+n_waves,:])*np.exp(q*d)
    
    
    b[n_max] = -2*1j*kzI[n_max]/k0
    
    A_c = np.zeros((2*n_waves,2*n_waves), dtype=complex)
    A_c[:n_waves,:] = A_R
    A_c[n_waves:,:] = A_T
    
    
    
    c = np.dot(np.linalg.inv(A_c),b)
    
    t3 = time()
    

    R = w[:n_waves,:].dot(c) #(17a)
    R[n_max] -= 1
    
    R2 = np.zeros(n_waves,dtype=complex)
    for i in range(n_waves):
        R2[i] = -1j*k0/kzI[i]*w[i+n_waves,:].dot(c)
    R2[n_max] += 1
    
   
    qkc = c*np.exp(q*d)
    Ts = np.zeros(n_waves, dtype = complex)
    for i in range(n_waves): # Se puede reducir aún más?
        #for k in range(2*n_waves):
          #   Ts[i] += c[k]*w[i,k]*np.exp(q[k]*d) #(18a)
        Ts[i] = np.sum(c*w[i,:]*np.exp(q*d))
    
    T = np.exp(-1j*kz*d)*Ts
    
    DE_r = np.abs(R)**2*np.real(kzI/k0/nI/np.cos(theta))
    DE_t = np.abs(T)**2*np.real(kzII/k0/nI/np.cos(theta))
    
    t4 = time()
    
    times = [t1-t0,t2-t1,t3-t2,t4-t3]
    
    Sy = np.zeros((n_waves,len(z_plot)))
    for iz in range(len(z_plot)):
        z = z_plot[iz]
        for i in range(n_waves):
            Sy[i][iz] = np.sum(c*w[i,:]*np.exp(q*z),dtype=complex)
            #Ux[iz] = np.sum(c*w[i+n_waves,:]*np.exp(q*z))
    # return DE_r, DE_t, times
    return Sy



