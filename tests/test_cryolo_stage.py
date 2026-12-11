"""
crYOLO commands share one voxel-size convention: tomograms are trained/predicted
at a fixed voxel size (10 A/px). import-training-picks computes the voxel
coordinates for the *resampled* volume from the source header alone;
cryolo-train/cryolo-predict resample and stage the real volumes (IMOD binvol is
faked here). Synthetic data only.
"""
import argparse
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
mrcfile = pytest.importorskip('mrcfile')
pytest.importorskip('starfile')

from aretomo3_preprocess.commands import cryolo_train as ct
from aretomo3_preprocess.commands import import_training_picks as itp
from aretomo3_preprocess.commands import pytom_match as pm
from aretomo3_preprocess.shared import cryolo_stage as cs
from aretomo3_preprocess.shared.discovery import mrc_dims

SRC_APIX = 9.78
SHAPE_ZYX = (34, 96, 68)           # nz, ny, nx  -> dims (68, 96, 34)


def _mrc(path, apix, shape=SHAPE_ZYX):
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.zeros(shape, dtype=np.float32))
        m.voxel_size = apix


def _script(path, body):
    path.write_text('#!/bin/sh\n' + body + '\n')
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_resampled_dims_follow_binvol_floor():
    # real data: July bin 6 volume, checked against IMOD binvol output
    assert cs.resampled_dims((682, 960, 340), 9.78, 10.0) == (666, 938, 332)
    assert cs.resampled_dims((100, 80, 60), 10.0, 10.0) == (100, 80, 60)
    assert cs.resampled_dims((100, 80, 60), 10.004, 10.0) == (100, 80, 60)


def test_staged_stem_matches_binvol_naming():
    assert cs.staged_stem('ts-001', Path('d/ts-001_Vol.mrc'), 9.78, 10.0) == 'ts-001_resampled_Vol'
    assert cs.staged_stem('ts-001', Path('d/ts-001_resampled_Vol.mrc'), 10.0, 10.0) == 'ts-001_resampled_Vol'
    assert cs.staged_stem('ts-001', Path('d/ts-001_Vol.mrc'), 10.0, 10.0) == 'ts-001_Vol'


@pytest.fixture
def fake_binvol(monkeypatch):
    calls = []

    def fake(src, dst, src_apix, target_apix, dry_run, imod_bin_dir=None):
        calls.append(Path(dst).name)
        if not dry_run:
            nx, ny, nz = cs.resampled_dims(mrc_dims(src), src_apix, target_apix)
            _mrc(dst, target_apix, (nz, ny, nx))
        return True
    monkeypatch.setattr(pm, '_resample_volume', fake)
    return calls


def _import_args(tmp_path, tool, **kw):
    base = dict(input=str(tmp_path / 'cmd2'), vol_suffix='', star_dir=str(tmp_path / 'stars'),
                star_suffix='_particles.star', select_ts=None, apix=10.0,
                particle_diameter=250.0, area_fraction=0.5, z_radius_px=None, boxsize=25,
                output=str(tmp_path / 'cryolo'), cryolo_tools_bin=tool, dry_run=False)
    base.update(kw)
    return argparse.Namespace(**base)


def _stars(tmp_path, tss):
    import pandas as pd
    import starfile
    d = tmp_path / 'stars'
    d.mkdir()
    for ts in tss:
        df = pd.DataFrame({'rlnCenteredCoordinateXAngst': [0.0], 'rlnCenteredCoordinateYAngst': [0.0],
                           'rlnCenteredCoordinateZAngst': [0.0]})
        starfile.write({'particles': df}, d / f'{ts}_particles.star', overwrite=True)


def test_import_uses_dims_of_resampled_volume_and_staged_name(tmp_path, monkeypatch):
    monkeypatch.setattr(itp, 'update_section', lambda **k: None)
    cmd2 = tmp_path / 'cmd2'
    cmd2.mkdir()
    for ts in ('ts-001', 'ts-002'):
        _mrc(cmd2 / f'{ts}_Vol.mrc', SRC_APIX)
    _stars(tmp_path, ('ts-001', 'ts-002'))
    tool = _script(tmp_path / 'coords2cbox.sh',
                   'for f in "$3"/*.coords; do b=$(basename "$f" .coords); touch "$7/$b.cbox"; done')
    sel = tmp_path / 'sel.csv'
    sel.write_text('ts_name,selected\nts-001,1\nts-002,0\n')

    itp.run(_import_args(tmp_path, tool, select_ts=str(sel)))

    coords = sorted((tmp_path / 'cryolo' / 'coords').glob('*.coords'))
    assert [c.name for c in coords] == ['ts-001_resampled_Vol.coords']      # subset + staged name
    nx, ny, nz = cs.resampled_dims(mrc_dims(cmd2 / 'ts-001_Vol.mrc'), SRC_APIX, 10.0)
    assert (nx, ny, nz) == (66, 93, 33)
    rows = [tuple(map(float, l.split())) for l in coords[0].read_text().splitlines()]
    # a particle at the volume centre lands at the centre of the *10 A/px* box
    assert rows[0][0] == pytest.approx(nx / 2) and rows[0][1] == pytest.approx(ny / 2)
    assert {int(r[2]) for r in rows} <= set(range(nz))
    assert (tmp_path / 'cryolo' / 'annot' / 'ts-001_resampled_Vol.cbox').exists()


@pytest.fixture
def train_tree(tmp_path):
    cmd2 = tmp_path / 'cmd2'
    cmd2.mkdir()
    annot = tmp_path / 'annot'
    annot.mkdir()
    for ts in ('ts-001', 'ts-002', 'ts-003'):
        _mrc(cmd2 / f'{ts}_Vol.mrc', SRC_APIX)
        (annot / f'{ts}_resampled_Vol.cbox').write_text('x')
    tool = _script(tmp_path / 'cryolo_train.sh', 'exit 0')
    return tmp_path, cmd2, annot, tool


def _train_args(tree, **kw):
    tmp_path, cmd2, annot, tool = tree
    base = dict(train_annot=str(annot), train_images=None, source_volumes=str(cmd2), vol_suffix='',
                target_apix=10.0, imod_dir=None, select_ts=None, output=str(tmp_path / 'model'),
                architecture='PhosaurusNet', input_size=1024, anchors=[32, 32], max_box_per_image=700,
                norm='STANDARD', filter_cutoff=0.3, filter_tmp_dir='filtered_tmp/',
                pretrained_weights=None, fine_tune=False, warmup_epochs=5, epochs=1, train_times=10,
                batch_size=4, lr=1e-4, object_scale=5.0, no_object_scale=1.0, coord_scale=1.0,
                class_scale=1.0, gpu=0, cryolo_train_bin=tool, dry_run=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_train_stages_only_selected_ts_and_dims_match(train_tree, fake_binvol, monkeypatch):
    monkeypatch.setattr(ct, 'update_section', lambda **k: None)
    tmp_path = train_tree[0]
    sel = tmp_path / 'sel.csv'
    sel.write_text('ts_name,selected\nts-001,1\nts-002,0\nts-003,1\n')

    ct.run(_train_args(train_tree, select_ts=str(sel)))

    images = tmp_path / 'model' / 'train_images'
    assert sorted(p.name for p in images.iterdir()) == ['ts-001_resampled_Vol.mrc', 'ts-003_resampled_Vol.mrc']
    assert all(p.is_symlink() for p in images.iterdir())
    assert sorted(p.name for p in (tmp_path / 'model' / 'train_annot').iterdir()) == \
        ['ts-001_resampled_Vol.cbox', 'ts-003_resampled_Vol.cbox']
    assert sorted(fake_binvol) == ['ts-001_resampled_Vol.mrc', 'ts-003_resampled_Vol.mrc']
    import json
    cfg = json.loads((tmp_path / 'model' / 'config.json').read_text())
    assert cfg['train']['train_image_folder'] == str(images.resolve())


def test_train_stops_when_staged_dims_disagree(train_tree, monkeypatch):
    monkeypatch.setattr(ct, 'update_section', lambda **k: None)

    def wrong(src, dst, src_apix, target_apix, dry_run, imod_bin_dir=None):
        _mrc(dst, target_apix, (33, 93, 65))       # one voxel short in x
        return True
    monkeypatch.setattr(pm, '_resample_volume', wrong)
    with pytest.raises(SystemExit):
        ct.run(_train_args(train_tree))
