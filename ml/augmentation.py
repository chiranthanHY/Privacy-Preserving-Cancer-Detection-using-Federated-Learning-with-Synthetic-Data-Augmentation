"""
ml/augmentation.py
Shree Gowda — Synthetic Data Augmentation (geometric)

Applies geometric augmentation to each node's local training data
*independently* — nothing is combined or shared across nodes, so this
still preserves the federated-learning privacy guarantee.

For each node (node1, node2, node3):
  1. Load X.npy, y.npy   (created by ml/partition.py)
  2. Use Keras ImageDataGenerator to generate augmented versions
  3. Concatenate original + augmented images, shuffle
  4. Save as X_aug.npy, y_aug.npy in the same node folder

Requires: ml/partition.py has already been run (data/node*/X.npy exists)

Output: data/node1/X_aug.npy, y_aug.npy   (same for node2, node3)
        data/augmentation_preview.png     (visual sanity check)
"""
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Resolve paths relative to the project root (parent of this ml/ directory)
_ML_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_ML_DIR)
DATA_DIR = os.path.join(_ROOT, "data")

NODES = ["node1", "node2", "node3"]
AUG_MULTIPLIER = 1  # 1 = roughly doubles each node's dataset

datagen = ImageDataGenerator(
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    fill_mode="nearest",
)


def augment_node(node_name):
    node_dir = os.path.join(DATA_DIR, node_name)
    X_path = os.path.join(node_dir, "X.npy")
    y_path = os.path.join(node_dir, "y.npy")

    if not (os.path.exists(X_path) and os.path.exists(y_path)):
        print(f"[WARN] {node_name}: X.npy/y.npy not found — skipping (run partition.py first)")
        return

    X = np.load(X_path)
    y = np.load(y_path)
    print(f"\n{node_name}: original data shape X={X.shape}, y={y.shape}")

    n_original = len(X)
    batch_size = 32
    n_needed = n_original * AUG_MULTIPLIER
    n_batches = int(np.ceil(n_needed / batch_size))

    gen = datagen.flow(X, y, batch_size=batch_size, seed=42)
    aug_images, aug_labels = [], []
    for _ in range(n_batches):
        X_batch, y_batch = next(gen)
        aug_images.append(X_batch)
        aug_labels.append(y_batch)

    X_aug_only = np.concatenate(aug_images, axis=0)[:n_needed]
    y_aug_only = np.concatenate(aug_labels, axis=0)[:n_needed]

    X_combined = np.concatenate([X, X_aug_only], axis=0).astype(np.float32)
    y_combined = np.concatenate([y, y_aug_only], axis=0).astype(np.int64)

    # Shuffle so originals/augmented samples aren't sitting in separate blocks
    rng = np.random.default_rng(seed=42)
    perm = rng.permutation(len(X_combined))
    X_combined, y_combined = X_combined[perm], y_combined[perm]

    np.save(os.path.join(node_dir, "X_aug.npy"), X_combined)
    np.save(os.path.join(node_dir, "y_aug.npy"), y_combined)
    np.save(os.path.join(node_dir, "X_geom_aug.npy"), X_combined)
    np.save(os.path.join(node_dir, "y_geom_aug.npy"), y_combined)
    print(f"{node_name}: augmented data shape X_aug={X_combined.shape}, y_aug={y_combined.shape}")
    print(f"  -> saved to {node_dir}/X_aug.npy, y_aug.npy (and X_geom_aug.npy)")


def preview_samples(node_name="node1", n=5, save_path=None):
    """Visual sanity check: n originals vs n augmented images, side by side."""
    import matplotlib.pyplot as plt

    node_dir = os.path.join(DATA_DIR, node_name)
    X = np.load(os.path.join(node_dir, "X.npy"))[:n]
    y = np.load(os.path.join(node_dir, "y.npy"))[:n]

    gen = datagen.flow(X, y, batch_size=n, shuffle=False, seed=42)
    X_aug, _ = next(gen)

    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    for i in range(n):
        axes[0, i].imshow(X[i])
        axes[0, i].set_title("original", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(np.clip(X_aug[i], 0, 1))
        axes[1, i].set_title("augmented", fontsize=9)
        axes[1, i].axis("off")

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(DATA_DIR, "augmentation_preview.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Saved augmentation preview to {save_path}")


def main():
    print("=" * 60)
    print("  Geometric Data Augmentation (per-node, local only)")
    print("=" * 60)
    for node in NODES:
        augment_node(node)

    preview_samples("node1")
    print("\n✅  augmentation.py finished.")


if __name__ == "__main__":
    main()
