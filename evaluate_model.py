# -*- coding: utf-8 -*-
"""
Created on Tue May  5 03:00:26 2026

@author: zarkm
"""

# 

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

from train_fnn import FNNRegressor


def polynomial(x, coefficients):
    return coefficients[2] * x**3 + coefficients[1] * x**2 + coefficients[0] * x


def load_demo_data(
    pattern_path="results/pattern_demo.npy",
    feature_path="results/features_demo.npy",
    model_path="results/fnn_demo.pt",
    target_dim=3,
):
    patterns = np.load(pattern_path)
    features = np.load(feature_path)

    X = torch.tensor(patterns, dtype=torch.float32)
    y_true = features[:, :target_dim]

    model = FNNRegressor(input_dim=patterns.shape[1], output_dim=target_dim)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        y_pred = model(X).numpy()

    return patterns, y_true, y_pred


def evaluate_model(
    pattern_path="results/pattern_demo.npy",
    feature_path="results/features_demo.npy",
    model_path="results/fnn_demo.pt",
    target_dim=3,
    max_plots=5,
    save_figures=False,
    output_dir="results",
):
    patterns, y_true, y_pred = load_demo_data(
        pattern_path=pattern_path,
        feature_path=feature_path,
        model_path=model_path,
        target_dim=target_dim,
    )

    mse = np.mean((y_pred - y_true) ** 2, axis=0)
    print("Per-coefficient MSE:", mse)
    print("Total MSE:", np.mean((y_pred - y_true) ** 2))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_show = min(max_plots, len(patterns))
    x_values = np.linspace(0, 1, 100)

    for i in range(n_show):
        coef_true = y_true[i]
        coef_pred = y_pred[i]

        phase_true = polynomial(x_values, coef_true) * 180 / np.pi
        phase_pred = polynomial(x_values, coef_pred) * 180 / np.pi

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        # Left: input diffraction pattern
        axes[0].plot(patterns[i])
        axes[0].set_title(f"Input diffraction pattern (sample {i})")
        axes[0].set_xlabel("Interpolated angle index")
        axes[0].set_ylabel("Diffraction efficiency")
        axes[0].grid(True)

        # Right: predicted vs true bending
        axes[1].plot(x_values, phase_pred, label="Predicted bending")
        axes[1].plot(x_values, phase_true, label="True bending")
        axes[1].set_title(f"Predicted vs true bending (sample {i})")
        axes[1].set_xlabel("z/d")
        axes[1].set_ylabel("Phase (degrees)")
        axes[1].grid(True)
        axes[1].legend()

        plt.tight_layout()

        if save_figures:
            fig_path = output_dir / f"eval_sample_{i}.png"
            plt.savefig(fig_path, dpi=150, bbox_inches="tight")
            print(f"Saved figure to: {fig_path}")

        plt.show()

        print(f"\nSample {i}")
        print("True coefficients:     ", coef_true)
        print("Predicted coefficients:", coef_pred)


def main():
    evaluate_model(
        pattern_path="results/pattern_demo.npy",
        feature_path="results/features_demo.npy",
        model_path="results/fnn_demo.pt",
        target_dim=3,
        max_plots=5,
        save_figures=False,
        output_dir="results",
    )


if __name__ == "__main__":
    main()