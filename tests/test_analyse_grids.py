"""Per-grid lamella clustering in analyse (synthetic; needs scikit-learn)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
pytest.importorskip('sklearn')

from aretomo3_preprocess.commands.analyse import _cluster_per_grid


def _blobs(centres, n=5, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([c + rng.normal(0, 0.01, (n, 2)) for c in centres])


def test_clusters_are_per_grid_with_global_ids():
    # Both grids use the SAME stage coordinates (different stage frames):
    # a joint fit would merge them; per-grid fit must keep them apart.
    X = np.vstack([_blobs([(0, 0), (10, 10)]), _blobs([(0, 0), (10, 10)])])
    names = [f'ts-{i:03d}' for i in range(20)]
    grid = {n: (1 if i < 10 else 2) for i, n in enumerate(names)}
    ids, n_cl, g = _cluster_per_grid(X, names, [2, 2], grid)
    assert n_cl == 4
    assert set(ids[:10]) == {0, 1} and set(ids[10:]) == {2, 3}
    assert g[:10] == [1] * 10 and g[10:] == [2] * 10


def test_wrong_number_of_values_raises():
    X = _blobs([(0, 0), (5, 5)])
    names = [f'ts-{i}' for i in range(10)]
    with pytest.raises(ValueError):
        _cluster_per_grid(X, names, [2, 2], {n: 1 for n in names})


def test_single_int_single_grid_back_compat():
    X = _blobs([(0, 0), (5, 5)])
    names = [f'ts-{i}' for i in range(10)]
    ids, n_cl, _ = _cluster_per_grid(X, names, 2, {})
    assert n_cl == 2 and set(ids) == {0, 1}
