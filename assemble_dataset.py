# -*- coding: utf-8 -*-
"""
Created on Tue May  5 01:44:32 2026

@author: zarkm
"""


from pathlib import Path
import numpy as np


def assemble_dataset(pattern_files, feature_files, output_pattern_file, output_feature_file):
    if len(pattern_files) != len(feature_files):
        raise ValueError("pattern_files and feature_files must have the same length")

    pattern_batches = []
    feature_batches = []

    for p_file, f_file in zip(pattern_files, feature_files):
        patterns = np.load(p_file)
        features = np.load(f_file)

        if patterns.shape[0] != features.shape[0]:
            raise ValueError(
                f"Mismatch between samples in {p_file} and {f_file}: "
                f"{patterns.shape[0]} vs {features.shape[0]}"
            )

        pattern_batches.append(patterns)
        feature_batches.append(features)

    all_patterns = np.concatenate(pattern_batches, axis=0)
    all_features = np.concatenate(feature_batches, axis=0)

    output_pattern_file = Path(output_pattern_file)
    output_feature_file = Path(output_feature_file)

    output_pattern_file.parent.mkdir(parents=True, exist_ok=True)
    output_feature_file.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_pattern_file, all_patterns)
    np.save(output_feature_file, all_features)

    print(f"Saved assembled patterns to: {output_pattern_file}")
    print(f"Saved assembled features to: {output_feature_file}")
    print(f"Patterns shape: {all_patterns.shape}")
    print(f"Features shape: {all_features.shape}")


def main():
    assemble_dataset(
        pattern_files=[
            "results/patternintrpld_demo.npy",
        ],
        feature_files=[
            "results/bateriafeaturesdemo.npy",
        ],
        output_pattern_file="results/pattern_demo.npy",
        output_feature_file="results/features_demo.npy",
    )


if __name__ == "__main__":
    main()