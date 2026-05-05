# -*- coding: utf-8 -*-
"""
Created on Tue May  5 01:01:31 2026

@author: zarkm
"""



import numpy as np
from scipy.interpolate import interp1d


def interpolate_patterns(pattern_file, theta_file, output_file, num_points=70):
    patterns = np.load(pattern_file)
    thetas = np.load(theta_file)

    thetas_deg = thetas * 180 / np.pi
    new_thetas = np.linspace(thetas_deg.min(), thetas_deg.max(), num_points)

    interpolated = np.zeros((patterns.shape[0], num_points))

    for i in range(patterns.shape[0]):
        interpolator = interp1d(thetas_deg, patterns[i])
        interpolated[i] = interpolator(new_thetas)

    np.save(output_file, interpolated)

    print(f"Saved interpolated patterns to: {output_file}")
    print(f"Original theta range: {thetas_deg.min():.3f} to {thetas_deg.max():.3f} deg")
    print(f"Interpolated to {num_points} points")


def main():
    interpolate_patterns(
        "results/bateriapatterndemo.npy",
        "results/bateriathetasdemo.npy",
        "results/patternintrpld_demo.npy",
        num_points=70,
    )


if __name__ == "__main__":
    main()