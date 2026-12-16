"""
Find exact and near-duplicate images between (and within) the training and
test sets of a folder-based image dataset.

Two images are:

- exact duplicates when their decoded RGB pixels are identical;
- near duplicates when the normalized cross-correlation of their
  grayscale, 64x64 (bilinear) thumbnails is >= ``threshold`` (default 0.995).

Only numpy and Pillow are needed, so the check can run without TensorFlow.

Usage:

    python src/find_duplicates.py --train-dir data/Training --test-dir data/Testing --output-dir results/duplicates
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_THRESHOLD = 0.995
DEFAULT_THUMB_SIZE = 64


def list_images(data_dir: Path) -> Tuple[List[Tuple[str, str]], List[str]]:
    """
    Return ``(path, label)`` pairs for every non-empty image file with a valid
    extension, plus the list of skipped files (empty or unsupported extension).
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    items: List[Tuple[str, str]] = []
    skipped: List[str] = []

    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for path in sorted(class_dir.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in VALID_EXTENSIONS or path.stat().st_size == 0:
                skipped.append(str(path))
                continue
            items.append((str(path), class_dir.name))

    return items, skipped


def _load(path: str, thumb_size: int) -> Optional[Tuple[str, np.ndarray]]:
    """Return (pixel hash, normalized thumbnail vector), or None if unreadable."""
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
    except Exception:
        return None

    pixels = np.asarray(rgb)
    digest = hashlib.sha256(
        str(pixels.shape).encode() + pixels.tobytes()
    ).hexdigest()

    thumb = rgb.convert("L").resize((thumb_size, thumb_size), Image.BILINEAR)
    vec = np.asarray(thumb, dtype=np.float32).ravel()
    vec = vec - vec.mean()
    norm = float(np.linalg.norm(vec))
    # A constant image has no structure to correlate; keep it as a zero vector.
    vec = vec / norm if norm > 0 else np.zeros_like(vec)
    return digest, vec


@dataclass
class ImageSet:
    paths: List[str]
    labels: List[str]
    hashes: List[str]
    vectors: np.ndarray  # shape (n, thumb_size * thumb_size), L2-normalized
    unreadable: List[str]


def load_image_set(items: Sequence[Tuple[str, str]], thumb_size: int = DEFAULT_THUMB_SIZE) -> ImageSet:
    paths, labels, hashes, vecs, unreadable = [], [], [], [], []
    for path, label in items:
        result = _load(path, thumb_size)
        if result is None:
            unreadable.append(path)
            continue
        paths.append(path)
        labels.append(label)
        hashes.append(result[0])
        vecs.append(result[1])
    vectors = np.stack(vecs) if vecs else np.zeros((0, thumb_size * thumb_size), np.float32)
    return ImageSet(paths, labels, hashes, vectors, unreadable)


def _near_pairs(a: np.ndarray, b: np.ndarray, threshold: float, same: bool, chunk: int = 512):
    """Yield (i, j, corr) for rows of a and b whose correlation is >= threshold."""
    for start in range(0, a.shape[0], chunk):
        block = a[start:start + chunk] @ b.T
        if same:
            # Only keep j > i to avoid self-pairs and double counting.
            rows = np.arange(start, start + block.shape[0])[:, None]
            block = np.where(np.arange(b.shape[0])[None, :] > rows, block, -np.inf)
        ii, jj = np.nonzero(block >= threshold)
        for i, j in zip(ii, jj):
            yield start + int(i), int(j), float(block[i, j])


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)


@dataclass
class LeakageResult:
    train: ImageSet
    test: ImageSet
    # Train/test pairs: (train index, test index, correlation, exact pixel match)
    cross_pairs: List[Tuple[int, int, float, bool]]
    # Group id per training image: near-duplicate training images share a group
    train_groups: List[int]
    # Near-duplicate pairs inside the training set: (i, j, correlation, exact)
    train_pairs: List[Tuple[int, int, float, bool]]
    # Group id per test image: near-duplicate test images share a group
    test_groups: List[int]
    threshold: float

    @property
    def train_indices_to_drop(self) -> List[int]:
        """Training images that are exact or near duplicates of any test image."""
        return sorted({i for i, _, _, _ in self.cross_pairs})

    @property
    def test_indices_exact(self) -> List[int]:
        return sorted({j for _, j, _, exact in self.cross_pairs if exact})

    @property
    def test_indices_near(self) -> List[int]:
        """Test images with at least one train match at or above the threshold (exact included)."""
        return sorted({j for _, j, _, _ in self.cross_pairs})

    @property
    def test_indices_unique(self) -> List[int]:
        """One test image per near-duplicate test group (the first one in sorted path order)."""
        first: Dict[int, int] = {}
        for j in sorted(range(len(self.test.paths)), key=lambda k: self.test.paths[k]):
            first.setdefault(self.test_groups[j], j)
        return sorted(first.values())


def _within_set_groups(images: ImageSet, threshold: float) -> Tuple[List[int], Dict[Tuple[int, int], Tuple[float, bool]]]:
    """Group images of one set that are exact or near duplicates of each other."""
    uf = _UnionFind(len(images.paths))
    pairs: Dict[Tuple[int, int], Tuple[float, bool]] = {}
    by_hash: Dict[str, List[int]] = {}
    for i, h in enumerate(images.hashes):
        by_hash.setdefault(h, []).append(i)
    for idx in by_hash.values():
        for a in idx[1:]:
            uf.union(idx[0], a)
            pairs[(idx[0], a)] = (1.0, True)
    for i, j, c in _near_pairs(images.vectors, images.vectors, threshold, same=True):
        uf.union(i, j)
        pairs.setdefault((i, j), (c, False))
    return [uf.find(i) for i in range(len(images.paths))], pairs


def analyze(
    train_items: Sequence[Tuple[str, str]],
    test_items: Sequence[Tuple[str, str]],
    threshold: float = DEFAULT_THRESHOLD,
    thumb_size: int = DEFAULT_THUMB_SIZE,
) -> LeakageResult:
    train = load_image_set(train_items, thumb_size)
    test = load_image_set(test_items, thumb_size)

    # Exact pixel matches between train and test.
    test_by_hash: Dict[str, List[int]] = {}
    for j, h in enumerate(test.hashes):
        test_by_hash.setdefault(h, []).append(j)

    cross: Dict[Tuple[int, int], Tuple[float, bool]] = {}
    for i, h in enumerate(train.hashes):
        for j in test_by_hash.get(h, []):
            cross[(i, j)] = (1.0, True)
    for i, j, c in _near_pairs(train.vectors, test.vectors, threshold, same=False):
        if (i, j) not in cross:
            cross[(i, j)] = (c, False)

    # Near-duplicate groups inside each set (exact matches included).
    train_groups, train_pairs = _within_set_groups(train, threshold)
    test_groups, _ = _within_set_groups(test, threshold)

    return LeakageResult(
        train=train,
        test=test,
        cross_pairs=sorted((i, j, c, e) for (i, j), (c, e) in cross.items()),
        train_groups=train_groups,
        train_pairs=sorted((i, j, c, e) for (i, j), (c, e) in train_pairs.items()),
        test_groups=test_groups,
        threshold=threshold,
    )


def summarize(result: LeakageResult, skipped_train: Sequence[str] = (), skipped_test: Sequence[str] = ()) -> Dict[str, object]:
    tr, te = result.train, result.test
    exact_test = set(result.test_indices_exact)
    near_test = set(result.test_indices_near)
    test_hash_counts = Counter(te.hashes)
    group_sizes = Counter(result.train_groups)
    cross_label_conflicts = sum(
        1 for i, j, _, _ in result.cross_pairs if tr.labels[i] != te.labels[j]
    )
    within_label_conflicts = sum(
        1 for i, j, _, _ in result.train_pairs if tr.labels[i] != tr.labels[j]
    )
    return {
        "threshold": result.threshold,
        "train_images_readable": len(tr.paths),
        "test_images_readable": len(te.paths),
        "train_unreadable": len(tr.unreadable),
        "test_unreadable": len(te.unreadable),
        "skipped_empty_or_unsupported": len(skipped_train) + len(skipped_test),
        "test_images_with_exact_pixel_match_in_train": len(exact_test),
        "test_images_with_near_match_in_train_incl_exact": len(near_test),
        "test_images_with_near_match_in_train_excl_exact": len(near_test - exact_test),
        "train_images_matching_any_test_image": len(result.train_indices_to_drop),
        "train_test_pairs_with_different_labels": cross_label_conflicts,
        "test_images_exact_duplicate_within_test": sum(c - 1 for c in test_hash_counts.values() if c > 1),
        "train_near_duplicate_pairs": len(result.train_pairs),
        "train_near_duplicate_pairs_with_different_labels": within_label_conflicts,
        "train_groups": len(group_sizes),
        "train_groups_with_more_than_one_image": sum(1 for s in group_sizes.values() if s > 1),
        "largest_train_group": max(group_sizes.values()) if group_sizes else 0,
        "test_images_without_train_match": len(te.paths) - len(near_test),
        "test_unique_images": len(result.test_indices_unique),
    }


def write_reports(result: LeakageResult, summary: Dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "duplicate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with open(output_dir / "train_test_duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_path", "train_label", "test_path", "test_label", "correlation", "exact_pixel_match"])
        for i, j, c, e in result.cross_pairs:
            w.writerow([result.train.paths[i], result.train.labels[i], result.test.paths[j], result.test.labels[j], f"{c:.6f}", e])

    with open(output_dir / "train_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_path", "label", "group_id"])
        for p, l, g in zip(result.train.paths, result.train.labels, result.train_groups):
            w.writerow([p, l, g])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find exact and near-duplicate images between train and test sets.")
    parser.add_argument("--train-dir", type=Path, default=Path("data/Training"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/Testing"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/duplicates"))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--thumb-size", type=int, default=DEFAULT_THUMB_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_items, skipped_train = list_images(args.train_dir)
    test_items, skipped_test = list_images(args.test_dir)
    result = analyze(train_items, test_items, args.threshold, args.thumb_size)
    summary = summarize(result, skipped_train, skipped_test)
    write_reports(result, summary, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
