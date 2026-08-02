"""
ml/train_fl_augmented.py
Shree Gowda — re-runs Federated Learning using each node's AUGMENTED data
(X_aug.npy / y_aug.npy) instead of the original X.npy / y.npy.

Reuses Rohith's federated_learning/ app (client_app.py, server_app.py, task.py)
almost entirely unmodified now that his own fixes are in place:
  - pyproject.toml: correct requires-python, flwr[simulation] extra
  - server_app.py: correct `Grid` import from flwr.serverapp
  - model.py: a permanent copy inside federated_learning/, so task.py's
    `from model import build_cnn` resolves even inside Flower's isolated
    run copy

This script does:
  1. Backs up each node's original X.npy/y.npy
  2. Copies X_aug.npy/y_aug.npy over X.npy/y.npy (what task.py's load_data reads)
  3. Temporarily patches client_app.py to call tf.keras.backend.clear_session()
     after each client's train()/evaluate() call -- this is the one remaining
     gap. Ray reuses the same worker process across rounds, so without this,
     TF/Keras state silently accumulates and OOM-kills clients partway through
     training (this is exactly what happened from round ~6 onward last time).
     Rohith's own separate train_federated.py script already does this, it
     just hasn't made it into client_app.py yet -- ask him to add it
     permanently once this is confirmed working.
  4. Runs the same `flwr run` simulation Rohith uses
  5. Renames the output model so it doesn't overwrite the plain FL run
  6. Restores original node data AND original client_app.py content, always,
     even if training fails

Requires: ml/augmentation.py has already been run
          (data/node1/X_aug.npy, node2/X_aug.npy, node3/X_aug.npy all exist)

Output: models/federated_augmented.h5
        results/fl_augmented_metrics.json
"""
import os
import shutil
import subprocess

_ML_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_ML_DIR)
DATA_DIR = os.path.join(_ROOT, "data")
FL_DIR = os.path.join(_ROOT, "federated_learning")
MODEL_DIR = os.path.join(_ROOT, "models")
RESULTS_DIR = os.path.join(_ROOT, "results")

NODES = ["node1", "node2", "node3"]


def swap_in_augmented_data():
    """Backup original X.npy/y.npy, replace with X_aug.npy/y_aug.npy."""
    for node in NODES:
        node_dir = os.path.join(DATA_DIR, node)
        x_orig, y_orig = os.path.join(node_dir, "X.npy"), os.path.join(node_dir, "y.npy")
        x_aug, y_aug = os.path.join(node_dir, "X_aug.npy"), os.path.join(node_dir, "y_aug.npy")
        x_bak, y_bak = os.path.join(node_dir, "X_orig_backup.npy"), os.path.join(node_dir, "y_orig_backup.npy")

        if not (os.path.exists(x_aug) and os.path.exists(y_aug)):
            raise FileNotFoundError(
                f"{node}/X_aug.npy or y_aug.npy not found. Run ml/augmentation.py first."
            )

        if not os.path.exists(x_bak):
            shutil.copy2(x_orig, x_bak)
        if not os.path.exists(y_bak):
            shutil.copy2(y_orig, y_bak)

        shutil.copy2(x_aug, x_orig)
        shutil.copy2(y_aug, y_orig)
        print(f"  ✓ {node}: swapped in augmented data (X_aug.npy → X.npy)", flush=True)


def restore_original_data():
    """Restore each node's original X.npy/y.npy from backup."""
    for node in NODES:
        node_dir = os.path.join(DATA_DIR, node)
        x_bak, y_bak = os.path.join(node_dir, "X_orig_backup.npy"), os.path.join(node_dir, "y_orig_backup.npy")
        x_orig, y_orig = os.path.join(node_dir, "X.npy"), os.path.join(node_dir, "y.npy")

        if os.path.exists(x_bak) and os.path.exists(y_bak):
            shutil.move(x_bak, x_orig)
            shutil.move(y_bak, y_orig)
            print(f"  ✓ {node}: restored original (non-augmented) data")


def patch_client_app_clear_session():
    """Temporarily add tf.keras.backend.clear_session() calls to client_app.py's
    train() and evaluate() functions, for this run only. Restored afterward.

    Root cause: Ray reuses the same worker process across FL rounds, so
    without clearing the Keras session, TF graph state from each client's
    model quietly accumulates round over round. This produced no symptoms
    for the first ~5 rounds, then caused Ray to OOM-kill clients from round
    ~6 onward -- exactly the failure pattern seen in the previous run.
    """
    path = os.path.join(FL_DIR, "client_app.py")
    if not os.path.exists(path):
        return None

    with open(path) as f:
        original = f.read()

    if "clear_session" in original:
        print("  ✓ client_app.py already calls clear_session() — leaving as-is")
        return None

    train_marker = (
        '    print(f"[Client {partition_id}] Train loss: '
        '{train_loss:.4f}, acc: {train_acc:.4f}")\n'
    )
    eval_marker = (
        '    print(f"[Client {partition_id}] Eval loss: '
        '{loss:.4f}, acc: {acc:.4f}")\n'
    )

    patched = original
    if train_marker in patched:
        patched = patched.replace(
            train_marker, train_marker + "    tf.keras.backend.clear_session()\n", 1
        )
    if eval_marker in patched:
        patched = patched.replace(
            eval_marker, eval_marker + "    tf.keras.backend.clear_session()\n", 1
        )

    if patched == original:
        print("  [WARN] Could not find expected lines to patch in client_app.py — "
              "skipping this fix (file may have changed). OOM risk from round ~6 "
              "onward remains a possibility.")
        return None

    print("  [FIX] client_app.py never calls tf.keras.backend.clear_session() — "
          "TF/Keras state accumulates across rounds since Ray reuses worker "
          "processes, which caused OOM crashes from round ~6 onward last time. "
          "Patching train()/evaluate() for this run only.")
    print("  [FIX] Consider adding tf.keras.backend.clear_session() permanently "
          "to federated_learning/client_app.py on Google Drive (end of both "
          "train() and evaluate(), after metrics are extracted) — Rohith's own "
          "train_federated.py already does this for the same reason.")

    with open(path, "w") as f:
        f.write(patched)
    return original


def restore_client_app(original):
    """Restore client_app.py's original content, if it was patched."""
    if original is None:
        return
    path = os.path.join(FL_DIR, "client_app.py")
    with open(path, "w") as f:
        f.write(original)
    print("  ✓ Restored original client_app.py")


# Known log strings that mean the simulation failed INTERNALLY even though
# `flwr run` itself may still exit with code 0 — kept as a general safety
# net regardless of which specific bug caused it.
_SILENT_FAILURE_MARKERS = [
    "Simulation raised an exception",
    "RuntimeDependencyInstallationError",
    "uv sync failed",
    "`ray` is not available",
    "No module named 'model'",
    "cannot import name 'Grid'",
]


def run_fl_simulation():
    print("\nRunning Flower FL simulation on augmented data (same config as Rohith's run)...")
    original_client_app = patch_client_app_clear_session()

    # `flwr run .` needs to `import federated_learning.server_app`, which only
    # works if the PARENT of federated_learning/ (i.e. PROJECT_ROOT) is on the
    # Python path.
    env = os.environ.copy()
    env["PYTHONPATH"] = _ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"

    try:
        # Stream output live AND capture it, so we can check for silent-failure
        # markers afterwards even if the process itself exits with code 0.
        process = subprocess.Popen(
            ["flwr", "run", ".", "--stream"],
            cwd=FL_DIR, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        captured_lines = []
        for line in process.stdout:
            print(line, end="")
            captured_lines.append(line)
        process.wait()
        full_output = "".join(captured_lines)

        if process.returncode != 0:
            raise RuntimeError("flwr run failed on augmented data — check output above")

        hit = next((m for m in _SILENT_FAILURE_MARKERS if m in full_output), None)
        if hit:
            raise RuntimeError(
                f"flwr run exited with code 0 but the simulation itself failed internally "
                f"(matched: \"{hit}\"). No client actually trained — this would otherwise "
                f"silently produce a stale/incorrect model. See the log above for the real error."
            )
    finally:
        restore_client_app(original_client_app)


def main():
    print("=" * 60, flush=True)
    print("  FL Training on Augmented Node Data", flush=True)
    print("=" * 60, flush=True)

    print("\nStep 1: Swapping in augmented data...", flush=True)
    swap_in_augmented_data()

    # Move any pre-existing federated_model.h5 out of the way BEFORE running,
    # so that if this run fails silently, we can't accidentally rename a
    # STALE file and report false success.
    default_model = os.path.join(MODEL_DIR, "federated_model.h5")
    stale_backup = os.path.join(MODEL_DIR, "federated_model.h5.pre_augmented_run_backup")
    preexisting = os.path.exists(default_model)
    if preexisting:
        shutil.move(default_model, stale_backup)
        print(f"  ✓ Moved pre-existing federated_model.h5 aside "
              f"(so we can tell a fresh result from a stale one)")

    try:
        run_fl_simulation()

        # server_app.py (Rohith's code) always saves to models/federated_model.h5 —
        # if it's here now, it's guaranteed fresh from THIS run.
        augmented_model = os.path.join(MODEL_DIR, "federated_augmented.h5")
        if os.path.exists(default_model):
            shutil.move(default_model, augmented_model)
            print(f"\n✓ Saved {augmented_model}")
        else:
            raise RuntimeError(
                "models/federated_model.h5 was NOT produced by this run — "
                "training did not actually happen despite flwr run exiting cleanly. "
                "Check the flwr output above for the real cause."
            )

        default_metrics = os.path.join(RESULTS_DIR, "fl_metrics.json")
        augmented_metrics = os.path.join(RESULTS_DIR, "fl_augmented_metrics.json")
        if os.path.exists(default_metrics):
            shutil.copy2(default_metrics, augmented_metrics)
            print(f"✓ Saved {augmented_metrics}")

    finally:
        # Restore Rohith's original model file so it isn't lost, whether this
        # run succeeded or failed.
        if preexisting and os.path.exists(stale_backup):
            shutil.move(stale_backup, default_model)
            print(f"  ✓ Restored original federated_model.h5")

        print("\nStep 3: Restoring original (non-augmented) node data...")
        restore_original_data()

    print("\n✅  train_fl_augmented.py finished.")


if __name__ == "__main__":
    main()
