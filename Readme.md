# RCWA and Deep Learning for Bending Estimation in Holographic Volume Gratings

This repository contains a cleaned mini-pipeline for simulating bent transmission holographic volume gratings with Rigorous Coupled Wave Analysis (RCWA) and estimating bending parameters from diffraction-efficiency curves with neural networks.

The project is based on research on numerical estimation of bending in holographic volume gratings using an RCWA shooting-method formulation and deep learning models for regression from simulated diffraction patterns.

## Overview

Bending in holographic volume gratings modifies the diffraction response of the structure. In this project, bending is modeled as a phase term in the dielectric permittivity expansion of the grating, parameterized by a polynomial in the normalized depth coordinate.

The workflow implemented here is:

1. Generate simulated diffraction-efficiency patterns from a bent grating model
2. Interpolate the patterns onto a common angular grid
3. Assemble a dataset of patterns and labels
4. Train a feedforward neural network to predict bending coefficients
5. Evaluate the predicted bending against the ground truth

This repository is a cleaned public-facing subset of a broader research codebase. The current version focuses on a minimal and readable end-to-end pipeline.

## Physical model

The optical model follows an RCWA-based formulation for transmission holographic gratings with bending. The bending is represented through a polynomial phase function

W(z) = a1 (z/d) + a2 (z/d)^2 + a3 (z/d)^3

embedded in the dielectric permittivity expansion. The resulting coupled system is solved numerically with a shooting-method approach.

In the associated research work, the RCWA-SM approach was compared against FDTD and Kubota-based reference models, and deep learning models were trained to estimate bending parameters from diffraction-efficiency curves.

## Current pipeline

The cleaned mini-pipeline currently includes the following steps:

- `rcwa_core.py`  
  Core RCWA-related helper functions and optical geometry utilities

- `generate_dataset.py`  
  Generates raw diffraction-pattern samples and associated labels from the bent-grating RCWA model

- `interpolate_patterns.py`  
  Interpolates raw diffraction patterns onto a common angular grid

- `assemble_dataset.py`  
  Merges interpolated pattern batches and label batches into a final training dataset

- `train_fnn.py`  
  Trains a simple feedforward neural network on the assembled dataset

- `evaluate_model.py`  
  Evaluates the trained model by comparing predicted and true bending coefficients and plotting bending profiles

## Repository structure

```text
.
├── rcwa_core.py
├── generate_dataset.py
├── interpolate_patterns.py
├── assemble_dataset.py
├── train_fnn.py
├── evaluate_model.py
├── sm_aux.py
├── results/
└── archive/