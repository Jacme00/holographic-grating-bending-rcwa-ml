# -*- coding: utf-8 -*-
"""
Created on Mon Jul  3 11:37:38 2023

@author: Jaume
"""


import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as si
from time import *
from sm_aux import *
import random

numiter=2100
numpunts=70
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





#%% SIM A


resultat=np.zeros((numiter, numpunts))
parametress=np.zeros((numiter, 7))

for ss in range(numiter):
    print(ss)
    d = random.uniform(10, 20)
    n1 = random.uniform(0.01, 0.03)
    # thetar = Snell(random.uniform(10.95, 17.45)*np.pi/180,1.63,1)
    
    thetar = 4.8*np.pi/180
    thetao = 69.2*np.pi/180

    lambda0 = 0.633
    n0 = 1.49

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

    opt_indices = 'nnn'
    n_air = 1
    n0 = 1.63
    if opt_indices == 'nnn': 
        nI = nII = n0 
    elif opt_indices == 'ana': 
        nI = nII = n_air


    #What if there is a binary grating. Is theta2 well-defined?

    # Refractive index modulation and grating depth




    plt.close('all')
    z_plot = np.linspace(-10, 5, 2000)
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
    polinomi=[random.random()-0.5,random.random()-0.5,random.random()-0.5]
    DE_r = []; DE_t = []
    for index in range(len(sims)):
        sim = sims[index]
        print(sim)
    
        DE_r.append(np.zeros((N,len(thetas))))
        DE_t.append(np.zeros((N,len(thetas))))
        
        Ws = np.zeros(500)
        for i in range(len(Ws)):
            l = i/len(Ws)
    
            if sim == 'A':
                Ws[i] += K*(polinomi[0]*l+polinomi[1]*l**2+polinomi[2]*l**3)
            elif sim == 'B':
                Ws[i] += K*0.7
            elif sim == 'C':
                Ws[i] += K*0.7*l
            elif sim == 'D':
                Ws[i] += K*0.7*l**2
            elif sim == 'E':
                Ws[i] += K*0.7*l**3
            else:
                pass
                
        coefs = coef_eps_bending('sin', 20, [n0,n1], Ws, z0_Array)
        grating = [coefs, [lambda_g, phi], d, nI, nII]
    
        for ii in range(len(thetas)):
            if ii==0: print('For the first step:')
            t0 = time()
            #print(ii)
            theta = thetas[ii]   
            incidence = [lambda0, theta, n0]
            
            
            
            dim = 2*N # Shape of the vector containing both Sy and Ux
            
            p = 0 #-n_max, ..., n_max
            
            Sy = []; Ux = []; z_solv = []
            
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
            
                sol = si.solve_ivp(fun, [d, 0], Y0, t_eval=z0, args=[n_max, grating, incidence]) #[d, 0] to be Y0 = Y(d)?
                #sol1 = si.solve_ivp(fun, [0, d], Y0)
                
                z_solv.append(sol.t)
                Sy.append(sol.y[:N])
                Ux.append(sol.y[N:])
            
        
            t2 = time()-t0
            if ii==0: print('-Every particular solution is obtained, which added up to {:.4f} s'.format(t2-t1))
            
            M_a = np.zeros((N,N),dtype=complex) # Matrix to solve for the coefficients a
            for i in range(N):
                for p in range(N):
                    M_a[i,p] = kzI[i]*Sy[p][i][-1]+1j*k0*Ux[p][i][-1]
                    
            b = np.zeros(N,dtype=complex) #Independent vector term
            b[n_max] = 2*kzI[n_max]
            
            a = np.linalg.solve(M_a,b) 
            
            
            t3 = time()-t0
            if ii==0: print('-{:.4f} s for the linear combination coefficients'.format(t3-t2))
            
            S = np.zeros(N,dtype=complex)
            
            coefR = np.zeros(N,dtype=complex) #(17a)
            for i in range(N):
                for j in range(N):
                    S[j] = Sy[j][i][-1] #Sy^{(i)}(0;p), with p = j + n_max
                coefR[i] = np.sum(S*a)
            coefR[n_max] -= 1
            
            coefT = a
        
            DE_r[index][:,ii] = np.abs(coefR)**2*np.real(kzI/k0/nI/np.cos(theta))
            DE_t[index][:,ii] = np.abs(coefT)**2*np.real(kzII/k0/nI/np.cos(theta))
    
        #print(eficiencia)
        
        
        
            Sy_CL = []
            for i in range(N): # For each mode
                aux = np.zeros(len(z0),dtype=complex)
                for p_index in range(N): # For each particular solution
                    p = p_index - n_max
                    Sy_z_p = Sy[p_index][i]
                    aux += Sy_z_p*a[p_index] # Every term of the linear combination
                Sy_CL.append(aux)
            
            t4 = time()-t0
            if ii == 0: print('-Last steps in {:.4f} s'.format(t4-t3))
            
            print(str(ii)+'/'+str(len(thetas))+': {:.2f}s'.format(t4))
            index1 = 0
            n_chosen1=-3
            resultat[ss,:]=DE_t[index1][n_chosen1,:]
            parametress[ss,0]=polinomi[0]
            parametress[ss,1]=polinomi[1]
            parametress[ss,2]=polinomi[2]
            parametress[ss,3]=d
            parametress[ss,4]=n0
            parametress[ss,5]=n1
            parametress[ss,6]=thetar
            
            
            
np.save('bateriafeatures1111gay1111.npy', parametress)
np.save('bateriapattern1111gay1111.npy', resultat)
np.save('bateriathetas1111gay1111.npy', thetas)
            
            
            
    


#%%

