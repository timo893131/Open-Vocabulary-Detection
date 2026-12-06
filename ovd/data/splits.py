"""
Deterministic train / val / test split and nested training subsets.

Every image gets a rank from a SHA-1 hash of ``"{salt}:{file name}"``. Sorting by that
rank gives a fixed order that does not depend on how the files were listed, on the
OS, or on Python's hash seed, so anyone can rebuild the same split from the file
names alone.

- test (1,000): reported once at the end; never used to choose anything.
- val  (500):   threshold and setting selection.
- train (rest): fine-tuning, and the pool the data-efficiency subsets come from.

Training subsets for the data-efficiency curve are nested per seed: the first N
images of one seeded order, so 10 ⊂ 50 ⊂ 100 ⊂ 500 ⊂ all. A larger budget always
contains the smaller one, which keeps the curve from being dominated by which
particular images were drawn at each size.
"""
import hashlib

SPLIT_SALT = "shel5k-split-v1"
N_TEST = 1000
N_VAL = 500


def _rank(salt, name):
    return hashlib.sha1(f"{salt}:{name}".encode("utf-8")).hexdigest()


def make_split(names, n_test=N_TEST, n_val=N_VAL, salt=SPLIT_SALT):
    """names -> {"train": [...], "val": [...], "test": [...]} (each sorted by name)."""
    names = sorted(set(names))
    if len(names) < n_test + n_val + 1:
        raise ValueError(f"need more than {n_test + n_val} images, got {len(names)}")
    order = sorted(names, key=lambda n: _rank(salt, n))
    split = {
        "test": order[:n_test],
        "val": order[n_test:n_test + n_val],
        "train": order[n_test + n_val:],
    }
    return {k: sorted(v) for k, v in split.items()}


def train_subset(train_names, n, seed):
    """First ``n`` training images in the seed's order (nested across n)."""
    order = sorted(train_names, key=lambda name: _rank(f"subset-seed{seed}", name))
    if n is None or n >= len(order):
        return sorted(order)
    return sorted(order[:n])
