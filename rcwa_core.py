# -*- coding: utf-8 -*-
"""
Created on Tue May  1 12:23:39 2026

@author: zarkm
"""


import numpy as np


def deg_to_rad(angle):
    """
    Convert degrees to radians.
    """
    return angle * np.pi / 180.0


def Snell(theta, n1, n2):
    """
    Snell's law:
        n1 * sin(theta1) = n2 * sin(theta2)

    Parameters
    ----------
    theta : float or np.ndarray
        Incident angle in radians.
    n1 : float
        Refractive index of incident medium.
    n2 : float
        Refractive index of transmitted medium.

    Returns
    -------
    float or np.ndarray
        Transmitted angle in radians.
    """
    return np.arcsin(n1 * np.sin(theta) / n2)


def Registro2(lambda0, theta_ref, theta_obj, n0, opt):
    """
    Compute grating period and slant angle from recording geometry.

    This follows the same structure used in the older RCWA helper code.

    Parameters
    ----------
    lambda0 : float
        Recording wavelength.
    theta_ref : float
        Reference beam angle in radians.
    theta_obj : float
        Object beam angle in radians.
    n0 : float
        Refractive index of the recording medium.
    opt : str
        'T' for transmission geometry or 'R' for reflection geometry.

    Returns
    -------
    list
        [lambda_grating, phi]
        lambda_grating : grating spatial period
        phi : slant angle of the fringes
    """
    beta = 2 * np.pi * n0 / lambda0

    theta2_ref = Snell(theta_ref, 1, n0)
    theta2_obj = Snell(theta_obj, 1, n0)

    if opt == "T":
        delta = theta2_ref - theta2_obj
    elif opt == "R":
        delta = np.pi - (np.abs(theta2_ref) + np.abs(theta2_obj))
    else:
        raise ValueError("opt must be 'T' or 'R'")

    K = 2 * beta * np.sin(delta / 2.0)
    lambda_grating = 2 * np.pi / K

    if opt == "T":
        phi = np.arctan(
            (np.sin(theta2_obj) - np.sin(theta2_ref))
            / (np.cos(theta2_obj) - np.cos(theta2_ref))
        )
    else:
        phi = np.arctan(
            (np.sin(theta2_obj) - np.sin(np.pi + theta2_ref))
            / (np.cos(theta2_obj) - np.cos(np.pi + theta2_ref))
        )

    return [lambda_grating, phi]


def coef_eps_bending(grating_type, n_eps, params_grating, W, z_plot):
    """
    Compute Fourier coefficients of a bent sinusoidal refractive-index grating.

    Parameters
    ----------
    grating_type : str
        Currently supports 'sin'.
    n_eps : int
        Maximum Fourier order retained.
    params_grating : list or tuple
        [n0, n1] where n0 is the average refractive index and n1 is the
        modulation amplitude.
    W : np.ndarray
        Bending phase profile along z.
    z_plot : np.ndarray
        z-grid used for the grating profile.

    Returns
    -------
    np.ndarray
        Complex array of shape (2*n_eps+1, len(z_plot)) containing the
        Fourier coefficients of epsilon.
    """
    eps = np.zeros((2 * n_eps + 1, len(z_plot)), dtype=complex)
    modes_eps = np.arange(-n_eps, n_eps + 1, dtype=int)

    Psi = W

    if grating_type == "sin":
        n0, n1 = params_grating
        for i, order in enumerate(modes_eps):
            if order == 0:
                eps[i, :] = n0**2
            elif order == 1 or order == -1:
                eps[i, :] = n0 * n1 * np.exp(1j * order * Psi)
    else:
        raise ValueError("Only grating_type='sin' is currently supported")

    return eps