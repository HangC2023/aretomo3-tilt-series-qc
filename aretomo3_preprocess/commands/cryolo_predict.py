"""
cryolo-predict — run a trained crYOLO model on reconstructed tomograms and
convert its picks to RELION5-compat per-TS star files.

Input tomograms are resampled to the model's training voxel size via IMOD
binvol if they aren't already there (same auto-resample-to-target_apix
logic pytom-ribo-auto/pytom-match use, shared/cryolo_stage.stage_at_apix:
the resampled copy is stored next to the source tomogram -- durable project
data -- and staged into --output/tomograms/ for crYOLO to read). Tomograms
already at the target voxel size are symlinked into the staging directory.
--select-ts restricts prediction to a subset of tilt series.

crYOLO writes CBOX_3D/<ts>.cbox per tomogram (CoordinateX/Y/Z = pick
center in the staged tomogram's own pixel grid, Confidence = score).
This command converts those to rlnCenteredCoordinateX/Y/ZAngst star
files (one per TS, plus a combined manifest), using the box
corner->center + px->Angstrom-at-volume-center math already validated in
this project's generate_cryolo_picker_crops.py / cryolo_cbox_to_relion5_star.py.

Typical usage
-------------
  aretomo3-preprocess cryolo-predict \\
      --input run001-cmd2-raw2/ --vol-suffix '' \\
      --config pytom_match_round4/cryolo_80S/config_cryolo_80S_finetune.json \\
      --weights pytom_match_round4/cryolo_80S/cryolo_model_80S_finetune.h5 \\
      --target-apix 10.0 --conf-threshold 0.1 \\
      --output run001-cryolo-80S-raw2 --gpu 0
"""
import argparse
import datetime
import shutil
import subprocess
import sys
from pathlib import Path

from aretomo3_preprocess.shared.discovery import find_volumes, mrc_dims
from aretomo3_preprocess.shared.project_json import update_section, args_to_dict
from aretomo3_preprocess.shared.project_state import resolve_selected_ts
from aretomo3_preprocess.shared.cryolo_stage import stage_at_apix

_CRYOLO_PREDICT_BIN = '/mnt/slinky-001/sconnell/local/miniconda3/envs/cryolo/bin/cryolo_predict.py'


def read_cbox(path):
    """Parse crYOLO's CBOX (STAR-format) file -- same minimal reader as
    generate_cryolo_picker_crops.py (duplicated to avoid a dependency on
    a project-local script outside this package)."""
    rows = []
    with open(path) as f:
        in_block = False
        cols = []
        for line in f:
            line = line.rstrip('\n')
            if line.strip() == 'data_cryolo':
                in_block = True
                cols = []
                continue
            if in_block and line.startswith('data_'):
                break
            if not in_block:
                continue
            if line.startswith('_'):
                cols.append(line.split()[0].lstrip('_'))
                continue
            if line.strip() and not line.startswith('loop_'):
                parts = line.split()
                if len(parts) == len(cols):
                    vals = [float('nan') if p == '<NA>' else float(p) for p in parts]
                    rows.append(dict(zip(cols, vals)))
    return rows


def add_parser(subparsers):
    p = subparsers.add_parser(
        'cryolo-predict',
        help='Predict particle picks with a trained crYOLO model and convert to RELION5 star',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )

    inp = p.add_argument_group('input')
    inp.add_argument('--input', '-i', required=True,
                     help='Directory of reconstructed tomograms (run-aretomo3 --cmd 2 output)')
    inp.add_argument('--vol-suffix', default='',
                     help='Volume suffix passed to find_volumes (e.g. "_b4"); default: main bin')
    inp.add_argument('--select-ts', default=None, metavar='CSV',
                     help='ts-select.csv (ts_name,selected); predict only this subset of TS')

    mdl = p.add_argument_group('model')
    mdl.add_argument('--config', required=True, help='crYOLO config.json used to train the model')
    mdl.add_argument('--weights', required=True, help='Trained model .h5')
    mdl.add_argument('--target-apix', type=float, default=10.0,
                     help='Voxel size (A/px) the model was trained at; inputs are '
                          'resampled to this via IMOD binvol if not already there')
    mdl.add_argument('--imod-dir', default=None, help='IMOD install dir (for binvol)')
    mdl.add_argument('--threshold', '-t', type=float, default=0.1,
                     help='crYOLO confidence threshold at prediction time')

    cvt = p.add_argument_group('star conversion')
    cvt.add_argument('--conf-threshold', type=float, default=0.0,
                     help='Additional post-hoc confidence cutoff applied when writing star files')

    out = p.add_argument_group('output')
    out.add_argument('--output', '-o', required=True,
                     help='Output directory; writes tomograms/, predict/, relion_import/')

    ctl = p.add_argument_group('run control')
    ctl.add_argument('--gpu', type=int, default=0)
    ctl.add_argument('--cryolo-predict-bin', dest='cryolo_predict_bin',
                     default=_CRYOLO_PREDICT_BIN,
                     help='Path to crYOLO\'s own cryolo_predict.py')
    ctl.add_argument('--dry-run', action='store_true')

    p.set_defaults(func=run)
    return p


def run(args):
    in_dir = Path(args.input)
    out_dir = Path(args.output)
    prefix = '[DRY RUN] ' if args.dry_run else ''
    sep = '─' * 70

    if not in_dir.is_dir():
        print(f'ERROR: --input {in_dir} not found')
        sys.exit(1)
    for label, path in [('--config', args.config), ('--weights', args.weights)]:
        if not Path(path).is_file():
            print(f'ERROR: {label} {path} not found')
            sys.exit(1)

    vols = find_volumes(in_dir, args.vol_suffix or None)
    if not vols:
        print(f'ERROR: no ts-*_Vol.mrc found in {in_dir}')
        sys.exit(1)

    selected_ts = resolve_selected_ts(args.select_ts)
    if selected_ts is not None:
        orig_n = len(vols)
        vols = [(ts, v) for ts, v in vols if ts in selected_ts]
        n_excl = orig_n - len(vols)
        if n_excl:
            print(f'TS selection: {n_excl} excluded, {len(vols)} remaining')

    staged_dir = out_dir / 'tomograms'
    print(sep)
    print(f'{prefix}Staging {len(vols)} TS at {args.target_apix:.2f} A/px -> {staged_dir}/')
    if not args.dry_run:
        staged_dir.mkdir(parents=True, exist_ok=True)

    staged = stage_at_apix(vols, args.target_apix, staged_dir, args.dry_run, args.imod_dir)

    if not staged:
        print('ERROR: no tomograms available after staging')
        sys.exit(1)

    if args.dry_run:
        print(f'{prefix}{len(staged)} TS staged (dry-run, nothing written)')
        return

    predict_dir = out_dir / 'predict'
    cmd = [args.cryolo_predict_bin,
           '-c', str(args.config), '-w', str(args.weights),
           '-i', str(staged_dir), '-o', str(predict_dir),
           '-g', str(args.gpu), '-t', str(args.threshold), '--tomogram']
    print(sep)
    print('crYOLO predict command:')
    print(f'  $ {" ".join(cmd)}')

    if shutil.which(args.cryolo_predict_bin) is None and not Path(args.cryolo_predict_bin).is_file():
        print(f'ERROR: cryolo_predict.py not found: {args.cryolo_predict_bin!r}')
        sys.exit(1)

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f'ERROR: cryolo_predict.py exited with code {result.returncode}')
        sys.exit(result.returncode)

    cbox_dir = predict_dir / 'CBOX_3D'
    if not cbox_dir.is_dir():
        print(f'ERROR: expected {cbox_dir} after prediction, not found')
        sys.exit(1)

    relion_dir = out_dir / 'relion_import'
    relion_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    import starfile

    print(sep)
    print(f'Converting picks -> {relion_dir}/  (conf-threshold={args.conf_threshold})')
    manifest_rows = []
    n_total = 0
    for ts, staged_vol in sorted(staged.items()):
        cbox_path = cbox_dir / f'{staged_vol.stem}.cbox'
        if not cbox_path.exists():
            print(f'  {ts}: SKIP (no cbox output at {cbox_path})')
            continue
        rows = read_cbox(cbox_path)
        nx, ny, nz = mrc_dims(staged_vol)
        ts_rows = []
        for row in rows:
            conf = row.get('Confidence', 0.0)
            if conf < args.conf_threshold:
                continue
            px = row['CoordinateX'] + row['Width'] / 2
            py = row['CoordinateY'] + row['Height'] / 2
            pz = row['CoordinateZ']
            ts_rows.append({
                'rlnTomoName': ts,
                'rlnCenteredCoordinateXAngst': (px - nx / 2) * args.target_apix,
                'rlnCenteredCoordinateYAngst': (py - ny / 2) * args.target_apix,
                'rlnCenteredCoordinateZAngst': (pz - nz / 2) * args.target_apix,
                'rlnAutopickFigureOfMerit': conf,
            })
        ts_out = relion_dir / f'{ts}_cryolo.star'
        starfile.write({'particles': pd.DataFrame(ts_rows)}, ts_out, overwrite=True)
        manifest_rows.append({'rlnTomoName': ts, 'rlnTomoImportParticleFile': str(ts_out.resolve())})
        n_total += len(ts_rows)
        print(f'  {ts}: {len(ts_rows)} picks (of {len(rows)} raw) -> {ts_out.name}')

    manifest_out = relion_dir / 'cryolo_picks_MANIFEST.star'
    starfile.write({'particles': pd.DataFrame(manifest_rows)}, manifest_out, overwrite=True)
    print(sep)
    print(f'Total: {n_total} picks across {len(manifest_rows)} TS -> {manifest_out}')

    update_section(
        section='cryolo_predict',
        values={
            'args': args_to_dict(args),
            'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
            'command': ' '.join(cmd),
            'n_picks': n_total,
            'predicted_ts': sorted(staged.keys()),
            'manifest': str(manifest_out.resolve()),
        },
        backup_dir=out_dir,
    )
