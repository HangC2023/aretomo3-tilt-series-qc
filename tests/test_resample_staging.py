"""
pytom resampled volumes live next to the AreTomo3 tomogram (durable); the pytom
staged/ dir only holds symlinks (disposable). Synthetic; IMOD binvol is faked.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
mrcfile = pytest.importorskip('mrcfile')

from aretomo3_preprocess.commands import pytom_match as pm
from aretomo3_preprocess.commands import pytom_ribo_auto as pra
from aretomo3_preprocess.shared.discovery import find_volumes


def _mrc(path, apix):
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.zeros((4, 4, 4), dtype=np.float32))
        m.voxel_size = apix


@pytest.fixture
def fake_binvol(monkeypatch):
    calls = []

    def fake(src, dst, src_apix, target_apix, dry_run, imod_bin_dir=None):
        calls.append(Path(dst).name)
        if not dry_run:
            _mrc(dst, target_apix)
        return True
    monkeypatch.setattr(pm, '_resample_volume', fake)
    return calls


@pytest.fixture
def tree(tmp_path):
    aretomo = tmp_path / 'run003'
    aretomo.mkdir()
    for ts in ('ts-001', 'ts-002'):
        _mrc(aretomo / f'{ts}_Vol.mrc', 9.78)
        for aux in ('.aln', '_CTF.txt', '_TLT.txt'):
            (aretomo / f'{ts}{aux}').write_text('x')
    return aretomo, tmp_path / 'pytom' / 'staged'


def test_resampled_lives_in_aretomo_dir_and_staged_is_symlink(tree, fake_binvol):
    aretomo, staged = tree
    pra._stage_resampled_tomograms(aretomo, staged, '', ['ts-001', 'ts-002'],
                                   10.0, False)
    for ts in ('ts-001', 'ts-002'):
        real = aretomo / f'{ts}_resampled_Vol.mrc'
        link = staged / f'{ts}_resampled_Vol.mrc'
        assert real.is_file() and not real.is_symlink()
        assert link.is_symlink() and link.resolve() == real.resolve()
        assert (staged / f'{ts}_TLT.txt').is_symlink()


def test_second_run_reuses_cached_file(tree, fake_binvol):
    aretomo, staged = tree
    pra._stage_resampled_tomograms(aretomo, staged, '', ['ts-001'], 10.0, False)
    pra._stage_resampled_tomograms(aretomo, staged, '', ['ts-001'], 10.0, False)
    assert fake_binvol == ['ts-001_resampled_Vol.mrc']   # binvol ran once


def test_deleting_pytom_dir_keeps_resampled_volume(tree, fake_binvol):
    import shutil
    aretomo, staged = tree
    pra._stage_resampled_tomograms(aretomo, staged, '', ['ts-001'], 10.0, False)
    shutil.rmtree(staged.parent)
    assert (aretomo / 'ts-001_resampled_Vol.mrc').is_file()
    # re-staging needs no new binvol
    pra._stage_resampled_tomograms(aretomo, staged, '', ['ts-001'], 10.0, False)
    assert fake_binvol == ['ts-001_resampled_Vol.mrc']


def test_legacy_regular_file_in_staged_is_adopted(tree, fake_binvol):
    aretomo, staged = tree
    staged.mkdir(parents=True)
    legacy = staged / 'ts-001_resampled_Vol.mrc'
    _mrc(legacy, 10.0)
    pra._stage_resampled_tomograms(aretomo, staged, '', ['ts-001'], 10.0, False)
    assert fake_binvol == []                              # not re-resampled
    assert (aretomo / 'ts-001_resampled_Vol.mrc').is_file()
    assert legacy.is_symlink()


def test_legacy_wrong_voxel_size_not_adopted(tree, fake_binvol):
    aretomo, staged = tree
    staged.mkdir(parents=True)
    _mrc(staged / 'ts-001_resampled_Vol.mrc', 9.0)        # stale, wrong size
    pra._stage_resampled_tomograms(aretomo, staged, '', ['ts-001'], 10.0, False)
    assert fake_binvol == ['ts-001_resampled_Vol.mrc']    # regenerated


def test_ensure_voxel_size_pytom_match_path(tree, fake_binvol):
    aretomo, staged = tree
    out = pm._ensure_voxel_size(aretomo / 'ts-001_Vol.mrc', 'ts-001', 10.0,
                                staged, False)
    assert out == staged / 'ts-001_resampled_Vol.mrc' and out.is_symlink()
    assert (aretomo / 'ts-001_resampled_Vol.mrc').is_file()


def test_find_volumes_ignores_resampled_unless_requested(tree, fake_binvol):
    aretomo, staged = tree
    pra._stage_resampled_tomograms(aretomo, staged, '', ['ts-001'], 10.0, False)
    assert [p for p, _ in find_volumes(aretomo)] == ['ts-001', 'ts-002']
    assert [p for p, _ in find_volumes(aretomo, '_resampled')] == ['ts-001']
