import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from typing import Tuple


def normalize_time_series(X: tf.Tensor) -> tf.Tensor:
    """
    Normalizes per feature across the time axis to [-1, 1].
    X shape: [B, T, F]
    """
    x_min = tf.reduce_min(X, axis=1, keepdims=True)
    x_max = tf.reduce_max(X, axis=1, keepdims=True)

    epsilon = 1e-6
    denom = tf.where((x_max - x_min) < epsilon,
                     epsilon,
                     (x_max - x_min))

    X_scaled = (X - x_min) / denom
    return X_scaled * 2.0 - 1.0


def get_polar_coordinates(X_norm: tf.Tensor) -> tf.Tensor:
    """Returns phi = arccos(X_norm)."""
    return tf.acos(X_norm)


def generate_gaf_matrices(phi: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Creates GASF and GADF matrices.
    Input: phi shape [B, T, F]
    Output: GASF/GADF shape [B, T, T, F]
    """
    cos_phi = tf.cos(phi)  # [B, T, F]
    sin_phi = tf.sin(phi)

    # Outer products across time
    # Einsum: batch b, time i, feature f  × batch b, time j, feature f → [b, i, j, f]
    GAF_S = tf.einsum('bif,bjf->bijf', cos_phi, cos_phi) - \
            tf.einsum('bif,bjf->bijf', sin_phi, sin_phi)

    GAF_D = tf.einsum('bif,bjf->bijf', sin_phi, cos_phi) - \
            tf.einsum('bif,bjf->bijf', cos_phi, sin_phi)

    return GAF_S, GAF_D


def time_series_to_gaf_tensor(X: tf.Tensor) -> tf.Tensor:
    """
    Converts [B, T, F] → [B, T, T, 2F]
    """
    X_norm = normalize_time_series(X)
    phi = get_polar_coordinates(X_norm)
    GAF_S, GAF_D = generate_gaf_matrices(phi)

    # Stack along channels → 2F channels
    final_gaf_tensor = tf.concat([GAF_S, GAF_D], axis=-1)

    return final_gaf_tensor

def plot_gaf_feature(gaf_tensor, feature_idx=0, title_prefix=""):
    """
    gaf_tensor: [T, T, 2F] (one sample)
    feature_idx: which feature to show (0..F-1)
    """

    gasf = gaf_tensor[:, :, feature_idx]            # GASF
    gadf = gaf_tensor[:, :, feature_idx + F]        # GADF

    plt.figure(figsize=(6, 3))

    plt.subplot(1, 2, 1)
    plt.imshow(gasf, cmap="rainbow", origin="upper")
    plt.title(f"{title_prefix} GASF (Feature {feature_idx})")
    plt.colorbar(fraction=0.046)

    plt.subplot(1, 2, 2)
    plt.imshow(gadf, cmap="rainbow", origin="upper")
    plt.title(f"{title_prefix} GADF (Feature {feature_idx})")
    plt.colorbar(fraction=0.046)

    plt.tight_layout()
    plt.show()

def plot_all_gaf_features(gaf_tensor):
    """
    gaf_tensor: [T, T, 2F] for one sample
    """
    T, _, C = gaf_tensor.shape
    F = C // 2

    plt.figure(figsize=(6, 3*F))

    for f in range(F):
        gasf = gaf_tensor[:, :, f]
        gadf = gaf_tensor[:, :, f + F]

        plt.subplot(F, 2, 2*f + 1)
        plt.imshow(gasf, cmap="rainbow", origin="upper")
        plt.title(f"GASF – Feature {f}")
        plt.colorbar(fraction=0.046)

        plt.subplot(F, 2, 2*f + 2)
        plt.imshow(gadf, cmap="rainbow", origin="upper")
        plt.title(f"GADF – Feature {f}")
        plt.colorbar(fraction=0.046)

    plt.tight_layout()
    plt.show()

def plot_gaf_rgb(gaf_tensor):
    """
    Creates a fake RGB visualization using the first 3 channels.
    """
    img = gaf_tensor[:, :, :3]
    img = (img - img.min()) / (img.max() - img.min())

    plt.imshow(img, origin="upper")
    plt.title("GAF Visualization (Fake RGB)")
    plt.axis("off")
    plt.show()

def save_all_gaf_features(gaf_tensor, filename="gaf_all_features.png"):
    T, _, C = gaf_tensor.shape
    F = C // 2

    plt.figure(figsize=(6, 3*F))

    for f in range(F):
        gasf = gaf_tensor[:, :, f]
        gadf = gaf_tensor[:, :, f + F]

        plt.subplot(F, 2, 2*f + 1)
        plt.imshow(gasf, cmap="rainbow", origin="upper")
        plt.title(f"GASF – Feature {f}")
        plt.colorbar(fraction=0.046)

        plt.subplot(F, 2, 2*f + 2)
        plt.imshow(gadf, cmap="rainbow", origin="upper")
        plt.title(f"GADF – Feature {f}")
        plt.colorbar(fraction=0.046)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {filename}")

if __name__ == '__main__':
    # Example patient time-series (6 time steps × 3 features)
    data_1 = np.array([
        [80, 120, 1.5],
        [85, 118, 1.8],
        [90, 115, 2.2],
        [95, 112, 2.5],
        [100,108, 3.0],
        [105,105, 3.5],
    ], dtype=np.float32)

    data_2 = np.array([
        [105,105, 3.5],
        [100,108, 3.0],
        [90, 115, 2.2],
        [85, 118, 1.8],
        [80, 120, 1.5],
        [80, 120, 1.5],
    ], dtype=np.float32)

    X_batch_np = np.stack([data_1, data_2], axis=0)  
    X_batch_tf = tf.constant(X_batch_np)

    print("Input Shape:", X_batch_tf.shape)

    gaf_output = time_series_to_gaf_tensor(X_batch_tf)

    print("GAF Output Shape:", gaf_output.shape) # Expected: [2, 6, 6, 6]  (2 channels × 3 features = 6)

    gaf_array = gaf_output.numpy()
    print("\n--- Verification ---")
    print("Image Resolution:", gaf_output.shape[1], "x", gaf_output.shape[2])
    print("Min/Max Values:", gaf_array.min(), "/", gaf_array.max())

    #Visualize the GAF
    sample = gaf_output[0]  # first patient
    save_all_gaf_features(sample, "patient1_gaf.png")
