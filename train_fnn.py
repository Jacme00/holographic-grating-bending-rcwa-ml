# -*- coding: utf-8 -*-
"""
Created on Tue May  5 01:51:26 2026

@author: zarkm
"""

# 

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split


class FNNRegressor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_dataset(pattern_path, feature_path, target_dim=3):
    X = np.load(pattern_path)
    y = np.load(feature_path)[:, :target_dim]

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    return X, y


def train_model(
    pattern_path="results/pattern_demo.npy",
    feature_path="results/features_demo.npy",
    output_model_path="results/fnn_demo.pt",
    target_dim=3,
    batch_size=4,
    epochs=200,
    learning_rate=1e-3,
    train_fraction=0.8,
    seed=123,
):
    torch.manual_seed(seed)

    X, y = load_dataset(pattern_path, feature_path, target_dim=target_dim)

    dataset = TensorDataset(X, y)
    n_total = len(dataset)
    n_train = max(1, int(train_fraction * n_total))
    n_val = n_total - n_train

    train_dataset, val_dataset = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = FNNRegressor(input_dim=X.shape[1], output_dim=target_dim)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

        train_loss /= n_train

        if n_val > 0:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    pred = model(xb)
                    loss = criterion(pred, yb)
                    val_loss += loss.item() * xb.size(0)
            val_loss /= n_val
        else:
            val_loss = float("nan")

        if epoch % 20 == 0 or epoch == epochs - 1:
            print(
                f"Epoch {epoch:4d} | "
                f"train loss = {train_loss:.6e} | "
                f"val loss = {val_loss:.6e}"
            )

    output_model_path = Path(output_model_path)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_model_path)

    print(f"Saved model to: {output_model_path}")

    return model


def main():
    train_model(
        pattern_path="results/pattern_demo.npy",
        feature_path="results/features_demo.npy",
        output_model_path="results/fnn_demo.pt",
        target_dim=3,
        batch_size=4,
        epochs=200,
        learning_rate=1e-3,
        train_fraction=0.8,
        seed=123,
    )


if __name__ == "__main__":
    main()