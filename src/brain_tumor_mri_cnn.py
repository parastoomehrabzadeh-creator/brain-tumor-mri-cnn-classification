"""
Brain Tumor MRI Classification with a Custom CNN

This script trains and evaluates a convolutional neural network for
four-class brain MRI image classification:

- glioma
- meningioma
- notumor
- pituitary

Expected dataset structure:

data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/

The dataset is not included in this repository because of file-size and
data-sharing restrictions.

Data leakage: the Training and Testing folders of this dataset share exact and
near-duplicate images (see src/find_duplicates.py). Near-duplicate training
images are always kept in the same train/validation subset. Pass
--remove-test-duplicates to also drop every training image that duplicates a
test image; the test set is never modified.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from find_duplicates import DEFAULT_THRESHOLD, DEFAULT_THUMB_SIZE, analyze, list_images, summarize


def set_reproducibility(seed: int = 20) -> None:
    """
    Seed Python, NumPy and TensorFlow.

    Some TensorFlow ops are still non-deterministic on GPU, so runs can
    differ slightly between machines.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_dataframe(data_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create a dataframe with image paths and class labels.

    Empty files and files with an unsupported extension are skipped and
    returned separately.
    """
    items, skipped = list_images(data_dir)
    df = pd.DataFrame(items, columns=["image_path", "label"])

    if df.empty:
        raise ValueError(f"No valid image files were found in {data_dir}")

    return df, skipped


def resolve_class_names(train_df: pd.DataFrame, test_df: pd.DataFrame) -> List[str]:
    """
    Return the sorted class names and make sure train and test use the same set,
    so class indices mean the same thing in both.
    """
    train_classes = sorted(train_df["label"].unique())
    test_classes = sorted(test_df["label"].unique())

    if train_classes != test_classes:
        raise ValueError(
            "Training and test sets have different classes: "
            f"train={train_classes}, test={test_classes}"
        )

    return train_classes


def grouped_validation_split(
    df: pd.DataFrame,
    groups: List[int],
    validation_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified train/validation split that keeps every near-duplicate group
    in one subset.
    """
    n_splits = max(2, int(round(1.0 / validation_size)))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, valid_idx = next(splitter.split(df, df["label"], groups=groups))

    train_groups = {groups[i] for i in train_idx}
    if any(groups[i] in train_groups for i in valid_idx):
        raise RuntimeError("A near-duplicate group was split between train and validation.")

    return df.iloc[train_idx].reset_index(drop=True), df.iloc[valid_idx].reset_index(drop=True)


def verify_images(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Verify that image files can be opened.

    Invalid or corrupted images are removed from the returned dataframe.
    """
    valid_rows = []
    invalid_files: List[str] = []

    for _, row in df.iterrows():
        image_path = row["image_path"]

        try:
            with Image.open(image_path) as img:
                img.verify()
            valid_rows.append(row)
        except Exception:
            invalid_files.append(image_path)

    clean_df = pd.DataFrame(valid_rows).reset_index(drop=True)

    return clean_df, invalid_files


def create_generators(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    image_size: Tuple[int, int],
    batch_size: int,
    class_names: List[str],
    seed: int,
) -> Tuple[tf.keras.preprocessing.image.DataFrameIterator, ...]:
    """Create Keras image data generators that share one fixed class order."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.10,
        fill_mode="nearest",
    )

    eval_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="image_path",
        y_col="label",
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=class_names,
        shuffle=True,
        seed=seed,
    )

    valid_gen = eval_datagen.flow_from_dataframe(
        dataframe=valid_df,
        x_col="image_path",
        y_col="label",
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=class_names,
        shuffle=False,
    )

    test_gen = eval_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col="image_path",
        y_col="label",
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=class_names,
        shuffle=False,
    )

    for gen in (valid_gen, test_gen):
        if gen.class_indices != train_gen.class_indices:
            raise ValueError(
                f"Class indices differ: train={train_gen.class_indices}, other={gen.class_indices}"
            )

    return train_gen, valid_gen, test_gen


def build_custom_cnn(input_shape: Tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Build a compact custom CNN model."""
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
            MaxPooling2D(pool_size=(2, 2)),

            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),

            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),

            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=Adamax(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            # Micro-averaged over the one-hot outputs at a 0.5 threshold; not
            # the same as the macro precision/recall reported on the test set.
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    return model


def compute_multiclass_specificity(cm: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute one-vs-rest TP, TN, FP, FN, sensitivity, and specificity."""
    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = cm.sum() - (tp + fp + fn)

    sensitivity = tp / np.maximum(tp + fn, 1)
    specificity = tn / np.maximum(tn + fp, 1)

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> None:
    """Save a confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_training_curves(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Save training and validation curves."""
    history_dict = history.history
    epochs = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(epochs, history_dict["loss"], label="Training loss")
    axes[0, 0].plot(epochs, history_dict["val_loss"], label="Validation loss")
    axes[0, 0].set_title("Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, history_dict["accuracy"], label="Training accuracy")
    axes[0, 1].plot(epochs, history_dict["val_accuracy"], label="Validation accuracy")
    axes[0, 1].set_title("Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, history_dict["precision"], label="Training precision")
    axes[1, 0].plot(epochs, history_dict["val_precision"], label="Validation precision")
    axes[1, 0].set_title("Precision (micro, threshold 0.5)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, history_dict["recall"], label="Training recall")
    axes[1, 1].plot(epochs, history_dict["val_recall"], label="Validation recall")
    axes[1, 1].set_title("Recall (micro, threshold 0.5)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()

    fig.suptitle("Model Training Metrics", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, object]:
    """Accuracy, macro scores, confusion matrix and per-class metrics."""
    # Fix the label list so a class that is never predicted still gets a row/column.
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    one_vs_rest = compute_multiclass_specificity(cm)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "n_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "class_order": class_names,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "per_class_support": {
            cls: int(value) for cls, value in zip(class_names, cm.sum(axis=1))
        },
        "per_class_sensitivity": {
            cls: float(value)
            for cls, value in zip(class_names, one_vs_rest["sensitivity"])
        },
        "per_class_specificity": {
            cls: float(value)
            for cls, value in zip(class_names, one_vs_rest["specificity"])
        },
    }


def evaluate_model(
    model: tf.keras.Model,
    test_gen: tf.keras.preprocessing.image.DataFrameIterator,
    output_dir: Path,
    subsets: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, object]:
    """
    Evaluate the model on the whole test set and save reports.

    ``subsets`` maps a subset name to a set of test image paths. Each subset
    is also evaluated on its own (with per-class metrics) and written to
    ``subset_metrics.csv``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(test_gen)
    y_pred = np.argmax(predictions, axis=1)
    y_true = np.asarray(test_gen.classes)

    idx_to_class = {v: k for k, v in test_gen.class_indices.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    metrics = compute_metrics(y_true, y_pred, class_names)
    cm = np.asarray(metrics["confusion_matrix"])

    subset_rows = []
    if subsets:
        filepaths = [os.path.normpath(p) for p in test_gen.filepaths]
        metrics["subsets"] = {}
        for name, paths in subsets.items():
            wanted = {os.path.normpath(p) for p in paths}
            mask = np.array([p in wanted for p in filepaths], dtype=bool)
            sub = compute_metrics(y_true[mask], y_pred[mask], class_names)
            metrics["subsets"][name] = sub
            for cls in class_names:
                rep = sub["classification_report"][cls]
                subset_rows.append(
                    {
                        "subset": name,
                        "class": cls,
                        "n_images": sub["per_class_support"][cls],
                        "sensitivity": sub["per_class_sensitivity"][cls],
                        "specificity": sub["per_class_specificity"][cls],
                        "precision": rep["precision"],
                        "f1": rep["f1-score"],
                        "subset_accuracy": sub["accuracy"],
                        "subset_n_images": sub["n_images"],
                    }
                )

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    pd.DataFrame(metrics["classification_report"]).transpose().to_csv(
        output_dir / "classification_report.csv"
    )
    if subset_rows:
        pd.DataFrame(subset_rows).to_csv(output_dir / "subset_metrics.csv", index=False)
    save_confusion_matrix_plot(cm, class_names, output_dir / "confusion_matrix.png")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a custom CNN for brain tumor MRI classification."
    )

    parser.add_argument("--train-dir", type=Path, default=Path("data/Training"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/Testing"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--validation-size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument(
        "--remove-test-duplicates",
        action="store_true",
        help="Drop training images that are exact or near duplicates of any test image.",
    )
    parser.add_argument(
        "--duplicate-threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Normalized-correlation threshold on 64x64 grayscale thumbnails.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    train_df, skipped_train = build_dataframe(args.train_dir)
    test_df, skipped_test = build_dataframe(args.test_dir)

    train_df, invalid_train = verify_images(train_df)
    test_df, invalid_test = verify_images(test_df)

    if invalid_train or invalid_test or skipped_train or skipped_test:
        invalid_report = {
            "skipped_train_files": skipped_train,
            "skipped_test_files": skipped_test,
            "invalid_train_files": invalid_train,
            "invalid_test_files": invalid_test,
        }
        (args.output_dir / "invalid_files.json").write_text(
            json.dumps(invalid_report, indent=2),
            encoding="utf-8",
        )

    class_names = resolve_class_names(train_df, test_df)

    # Find train/test duplicates and near-duplicate groups inside the training set.
    leakage = analyze(
        list(train_df.itertuples(index=False, name=None)),
        list(test_df.itertuples(index=False, name=None)),
        threshold=args.duplicate_threshold,
        thumb_size=DEFAULT_THUMB_SIZE,
    )
    leakage_summary = summarize(leakage, skipped_train, skipped_test)
    leaked_test = {leakage.test.paths[j] for j in leakage.test_indices_near}
    test_subsets = {
        "test_with_train_duplicate": leaked_test,
        "test_without_train_duplicate": set(leakage.test.paths) - leaked_test,
        "test_unique": {leakage.test.paths[j] for j in leakage.test_indices_unique},
    }
    # analyze() reads the same rows in the same order; keep them aligned.
    train_df = pd.DataFrame(
        {"image_path": leakage.train.paths, "label": leakage.train.labels}
    )
    groups = list(leakage.train_groups)

    if args.remove_test_duplicates:
        drop = set(leakage.train_indices_to_drop)
        keep = [i for i in range(len(train_df)) if i not in drop]
        train_df = train_df.iloc[keep].reset_index(drop=True)
        groups = [groups[i] for i in keep]
        leakage_summary["train_images_removed"] = len(drop)
    else:
        leakage_summary["train_images_removed"] = 0

    leakage_summary["train_images_used"] = len(train_df)
    (args.output_dir / "leakage_summary.json").write_text(
        json.dumps(leakage_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(leakage_summary, indent=2))

    train_df_final, valid_df = grouped_validation_split(
        train_df, groups, args.validation_size, args.seed
    )

    image_size = (args.image_size, args.image_size)

    train_gen, valid_gen, test_gen = create_generators(
        train_df=train_df_final,
        valid_df=valid_df,
        test_df=test_df,
        image_size=image_size,
        batch_size=args.batch_size,
        class_names=class_names,
        seed=args.seed,
    )

    num_classes = len(train_gen.class_indices)
    model = build_custom_cnn(
        input_shape=(args.image_size, args.image_size, 3),
        num_classes=num_classes,
    )

    model.summary()

    checkpoint_path = args.model_dir / "best_brain_tumor_cnn.keras"

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
        ),
        TensorBoard(log_dir=str(args.log_dir)),
    ]

    history = model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    model.save(args.model_dir / "final_brain_tumor_cnn.keras")
    save_training_curves(history, args.output_dir / "training_curves.png")

    # Evaluate the best checkpoint (lowest val_loss) explicitly. Keras 3 already
    # restores the best weights at the end of training, but Keras 2 (TF <= 2.15)
    # only does so when early stopping actually triggers.
    if checkpoint_path.exists():
        model = tf.keras.models.load_model(checkpoint_path)

    metrics = evaluate_model(model, test_gen, args.output_dir, subsets=test_subsets)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
