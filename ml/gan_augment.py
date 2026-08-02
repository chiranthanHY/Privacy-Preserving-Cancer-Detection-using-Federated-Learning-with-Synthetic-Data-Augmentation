"""
ml/gan_augment.py
Shree Gowda — Per-Class DCGAN Synthetic Data Augmentation

Trains one DCGAN per cancer class (all 4 classes) using the full global
dataset (X_all.npy / y_all.npy).  Generates N_PER_CLASS synthetic images
per class, distributes them evenly across node1 / node2 / node3, and
appends them to each node's X_aug.npy / y_aug.npy.

Privacy note
-----------
The GAN is trained on the aggregated dataset and synthetic images are
distributed — this models the scenario where a trusted data curator
(e.g. the hospital consortium) performs off-line augmentation before
the federated run.  Raw patient images never leave the nodes.

Run order
---------
1. ml/preprocess.py        -> data/X_all.npy, data/y_all.npy
2. ml/partition.py         -> data/node{1,2,3}/, data/test/
3. ml/augmentation.py      -> data/node*/X_aug.npy, y_aug.npy  (geometric)
4. ml/gan_augment.py       -> appends GAN images to each node's X_aug.npy
5. ml/train_federated_augmented.py  -> FL training on augmented data

Output
------
data/gan_synthetic/class_<N>_synthetic.npy   (raw generated arrays per class)
data/gan_synthetic/class_<N>_preview.png     (8-image visual sanity check)
data/gan_synthetic/gan_summary.json          (training loss history)
Each node's X_aug.npy / y_aug.npy updated in-place.
"""
import os
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# ── Paths ─────────────────────────────────────────────────────────────────────
_ML_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT    = os.path.dirname(_ML_DIR)
DATA_DIR = os.path.join(_ROOT, "data")
GAN_DIR  = os.path.join(DATA_DIR, "gan_synthetic")

# ── Hyperparameters ───────────────────────────────────────────────────────────
IMG_SIZE    = 224
LATENT_DIM  = 128        # larger latent space → more diverse samples
GAN_EPOCHS  = 150        # enough for 224×224 medical textures
N_PER_CLASS = 100        # synthetic images generated per class
BATCH_SIZE  = 16         # keep small for 224×224 on limited VRAM
NODES       = ["node1", "node2", "node3"]

with open(os.path.join(DATA_DIR, "class_map.json")) as f:
    CLASS_MAP = json.load(f)   # {"0": "Adenocarcinoma", ...}

NUM_CLASSES = len(CLASS_MAP)


# ── Architecture ──────────────────────────────────────────────────────────────

def build_generator(latent_dim: int = LATENT_DIM) -> models.Sequential:
    """
    Noise (latent_dim,) → RGB image (224, 224, 3)
    Upsampling path: 7 → 14 → 28 → 56 → 112 → 224  (five stride-2 blocks)
    """
    model = models.Sequential(name="generator", layers=[
        # Project & reshape
        layers.Dense(7 * 7 * 512, use_bias=False, input_shape=(latent_dim,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(0.2),
        layers.Reshape((7, 7, 512)),

        # 7 → 14
        layers.Conv2DTranspose(256, 4, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(0.2),

        # 14 → 28
        layers.Conv2DTranspose(128, 4, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(0.2),

        # 28 → 56
        layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(0.2),

        # 56 → 112
        layers.Conv2DTranspose(32, 4, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(0.2),

        # 112 → 224  — tanh output in [-1, 1]
        layers.Conv2DTranspose(3, 4, strides=2, padding="same",
                               use_bias=False, activation="tanh"),
    ])
    return model


def build_discriminator() -> models.Sequential:
    """
    RGB image (224, 224, 3) → real/fake probability scalar
    Downsampling path mirrors the generator upsampling.
    """
    model = models.Sequential(name="discriminator", layers=[
        # 224 → 112
        layers.Conv2D(32, 4, strides=2, padding="same",
                      input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.LeakyReLU(0.2),
        layers.Dropout(0.3),

        # 112 → 56
        layers.Conv2D(64, 4, strides=2, padding="same"),
        layers.LeakyReLU(0.2),
        layers.Dropout(0.3),

        # 56 → 28
        layers.Conv2D(128, 4, strides=2, padding="same"),
        layers.LeakyReLU(0.2),
        layers.Dropout(0.3),

        # 28 → 14
        layers.Conv2D(256, 4, strides=2, padding="same"),
        layers.LeakyReLU(0.2),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


# ── Loss functions ────────────────────────────────────────────────────────────

_bce = tf.keras.losses.BinaryCrossentropy(from_logits=False)


def disc_loss(real_out, fake_out):
    # Label smoothing on real side (0.9 instead of 1.0) stabilises training
    real_loss = _bce(tf.ones_like(real_out) * 0.9, real_out)
    fake_loss = _bce(tf.zeros_like(fake_out),       fake_out)
    return real_loss + fake_loss


def gen_loss(fake_out):
    return _bce(tf.ones_like(fake_out), fake_out)


# ── Training step ─────────────────────────────────────────────────────────────

@tf.function
def train_step(images, generator, discriminator, gen_opt, disc_opt, batch_sz):
    noise = tf.random.normal([batch_sz, LATENT_DIM])
    with tf.GradientTape() as gt, tf.GradientTape() as dt:
        fake      = generator(noise, training=True)
        real_out  = discriminator(images, training=True)
        fake_out  = discriminator(fake,   training=True)
        g_loss    = gen_loss(fake_out)
        d_loss    = disc_loss(real_out, fake_out)

    gen_opt.apply_gradients(
        zip(gt.gradient(g_loss, generator.trainable_variables),
            generator.trainable_variables))
    disc_opt.apply_gradients(
        zip(dt.gradient(d_loss, discriminator.trainable_variables),
            discriminator.trainable_variables))
    return g_loss, d_loss


# ── GAN training ──────────────────────────────────────────────────────────────

def train_gan_for_class(X_class: np.ndarray,
                        class_label: int,
                        epochs: int = GAN_EPOCHS):
    """Train a DCGAN on images from a single class.

    Args:
        X_class:     Float32 array in [0, 1], shape (N, 224, 224, 3)
        class_label: Integer class label (for logging only)
        epochs:      Training epochs

    Returns:
        Trained Keras generator model
        Dict with loss history {'gen': [...], 'disc': [...]}
    """
    class_name = CLASS_MAP.get(str(class_label), str(class_label))
    print(f"\n{'='*60}")
    print(f"  DCGAN — Class {class_label}: {class_name}  ({len(X_class)} images)")
    print(f"  Epochs: {epochs} | Batch: {BATCH_SIZE} | Latent: {LATENT_DIM}")
    print(f"{'='*60}")

    # Scale to [-1, 1] for tanh output
    X_train = X_class.astype(np.float32) * 2.0 - 1.0

    generator     = build_generator()
    discriminator = build_discriminator()
    gen_opt       = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    disc_opt      = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    gen_opt.build(generator.trainable_variables)
    disc_opt.build(discriminator.trainable_variables)

    batch_sz = min(BATCH_SIZE, len(X_train))
    dataset = (
        tf.data.Dataset.from_tensor_slices(X_train)
        .shuffle(len(X_train), seed=42)
        .batch(batch_sz, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )

    history = {"gen": [], "disc": []}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        g_vals, d_vals = [], []
        for batch in dataset:
            g, d = train_step(batch, generator, discriminator,
                              gen_opt, disc_opt, batch_sz)
            g_vals.append(float(g))
            d_vals.append(float(d))

        g_mean = float(np.mean(g_vals))
        d_mean = float(np.mean(d_vals))
        history["gen"].append(g_mean)
        history["disc"].append(d_mean)

        if epoch % 25 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"  epoch {epoch:>3}/{epochs}  "
                  f"gen={g_mean:.4f}  disc={d_mean:.4f}  "
                  f"({elapsed:.0f}s elapsed)")

    print(f"  ✓ Class {class_label} DCGAN trained in {time.time()-t0:.0f}s")
    tf.keras.backend.clear_session()
    return generator, history


# ── Synthetic image generation ────────────────────────────────────────────────

def generate_synthetic(generator, n: int = N_PER_CLASS) -> np.ndarray:
    """Sample `n` images from the trained generator.
    Returns float32 array in [0, 1], shape (n, 224, 224, 3)."""
    noise     = tf.random.normal([n, LATENT_DIM])
    generated = generator(noise, training=False).numpy()
    generated = np.clip((generated + 1.0) / 2.0, 0.0, 1.0)
    return generated.astype(np.float32)


# ── Visual preview ────────────────────────────────────────────────────────────

def save_preview(images: np.ndarray, save_path: str,
                 title: str = "GAN synthetic", n: int = 8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, len(images))
    fig, axes = plt.subplots(1, n, figsize=(2.5 * n, 3))
    if n == 1:
        axes = [axes]
    for i in range(n):
        axes[i].imshow(np.clip(images[i], 0, 1))
        axes[i].axis("off")
    plt.suptitle(title + " — inspect before trusting", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()
    print(f"  ✓ preview saved → {save_path}")


# ── Node distribution ─────────────────────────────────────────────────────────

def distribute_to_nodes(synthetic_by_class: dict):
    """Append synthetic images for every class to each node's X_aug.npy.

    synthetic_by_class: {class_label(int): np.ndarray shape (N,224,224,3)}
    Requires that augmentation.py has already been run so X_aug.npy exists.
    Falls back to X.npy / y.npy if X_aug.npy is missing (with a warning).
    """
    print("\nDistributing synthetic images to node folders...")
    for node in NODES:
        node_dir  = os.path.join(DATA_DIR, node)
        x_aug_p   = os.path.join(node_dir, "X_aug.npy")
        y_aug_p   = os.path.join(node_dir, "y_aug.npy")
        x_geom_p  = os.path.join(node_dir, "X_geom_aug.npy")
        y_geom_p  = os.path.join(node_dir, "y_geom_aug.npy")
        x_orig_p  = os.path.join(node_dir, "X.npy")
        y_orig_p  = os.path.join(node_dir, "y.npy")

        if os.path.exists(x_geom_p):
            X_base = np.load(x_geom_p)
            y_base = np.load(y_geom_p)
        elif os.path.exists(x_aug_p):
            X_base = np.load(x_aug_p)
            y_base = np.load(y_aug_p)
            # Save base to x_geom_p so subsequent runs start clean
            np.save(x_geom_p, X_base)
            np.save(y_geom_p, y_base)
        elif os.path.exists(x_orig_p):
            print(f"  [WARN] {node}: X_aug.npy not found — "
                  f"using X.npy as base (run augmentation.py first for best results)")
            X_base = np.load(x_orig_p)
            y_base = np.load(y_orig_p)
        else:
            print(f"  [SKIP] {node}: no data found — skipping")
            continue

        new_X_list = [X_base]
        new_y_list = [y_base]

        for label, synth_all in synthetic_by_class.items():
            # Give each node an equal share of the synthetic pool
            splits      = np.array_split(synth_all, len(NODES))
            node_idx    = NODES.index(node)
            chunk       = splits[node_idx]
            y_chunk     = np.full(len(chunk), label, dtype=np.int64)
            new_X_list.append(chunk)
            new_y_list.append(y_chunk)

        X_combined = np.concatenate(new_X_list, axis=0).astype(np.float32)
        y_combined = np.concatenate(new_y_list, axis=0).astype(np.int64)

        # Shuffle so synthetic images aren't clumped at the end
        rng  = np.random.default_rng(seed=42)
        perm = rng.permutation(len(X_combined))
        X_combined = X_combined[perm]
        y_combined = y_combined[perm]

        np.save(x_aug_p, X_combined)
        np.save(y_aug_p, y_combined)
        print(f"  ✓ {node}: X_aug={X_combined.shape}  y_aug={y_combined.shape}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(GAN_DIR, exist_ok=True)

    print("Loading global dataset...")
    X_all = np.load(os.path.join(DATA_DIR, "X_all.npy"))
    y_all = np.load(os.path.join(DATA_DIR, "y_all.npy"))
    print(f"  X_all: {X_all.shape}  y_all: {y_all.shape}")

    unique, counts = np.unique(y_all, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Class {u} ({CLASS_MAP[str(u)]}): {c} images")
        
    target_count = np.max(counts)
    print(f"\nTargeting balanced distribution: {target_count} images per class")

    synthetic_by_class = {}
    all_history        = {}

    for class_label in range(NUM_CLASSES):
        X_class = X_all[y_all == class_label]
        if len(X_class) == 0:
            print(f"  [SKIP] Class {class_label}: no images found")
            continue
            
        num_needed = target_count - len(X_class)
        if num_needed <= 0:
            print(f"  [SKIP] Class {class_label} ({CLASS_MAP[str(class_label)]}): already has {len(X_class)} images, no synthetic data needed.")
            continue
            
        print(f"\nTraining GAN for Class {class_label} to generate {num_needed} synthetic images...")

        generator, history = train_gan_for_class(
            X_class, class_label, epochs=GAN_EPOCHS)
        all_history[str(class_label)] = history

        synthetic = generate_synthetic(generator, n=num_needed)

        # Save raw arrays
        out_npy = os.path.join(GAN_DIR, f"class_{class_label}_synthetic.npy")
        np.save(out_npy, synthetic)
        print(f"  ✓ Saved {num_needed} synthetic images → {out_npy}")

        # Visual preview
        class_name = CLASS_MAP[str(class_label)]
        save_preview(
            synthetic,
            os.path.join(GAN_DIR, f"class_{class_label}_preview.png"),
            title=f"Class {class_label}: {class_name}",
        )

        synthetic_by_class[class_label] = synthetic

    # Save training loss history
    summary_path = os.path.join(GAN_DIR, "gan_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_history, f, indent=2)
    print(f"\n✓ GAN loss history saved → {summary_path}")

    distribute_to_nodes(synthetic_by_class)

    total_synthetic = sum(len(v) for v in synthetic_by_class.values())
    print(f"\n✅  gan_augment.py finished.")
    print(f"   Generated {total_synthetic} synthetic images dynamically to balance classes")
    print(f"   Inspect previews in: {GAN_DIR}/class_*_preview.png")
    print(f"   Next step: python ml/train_federated_augmented.py")


if __name__ == "__main__":
    main()
