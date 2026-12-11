"""
cryolo-train — train (or fine-tune) a crYOLO tomogram-picking model.

Thin wrapper around crYOLO's own `cryolo_train.py` CLI: builds the JSON
config it expects from plain arguments, then invokes it. The annotations
(--train-annot) are produced by import-training-picks and must be named like
the training volumes (ts-X_resampled_Vol.mrc / .cbox).

Training images, two ways:
  --source-volumes DIR   the AreTomo3 reconstructions (e.g. run003-cmd2-bin6).
                         The volumes of the annotated TS are resampled to
                         --target-apix (default 10 A/px) with IMOD binvol --
                         the same resampling pytom and cryolo-predict use; the
                         resampled copy is stored next to the source volume and
                         symlinked into <output>/train_images/ -- and their
                         dimensions are checked against those import-training-
                         picks assumed when it wrote the voxel coordinates.
  --train-images DIR     volumes that are already staged at the right voxel size.

--select-ts restricts training to a subset of the annotated tilt series
(ts-select.csv, ts_name,selected); the other annotations are ignored.

Typical usage
-------------
  # Fine-tune the generic pretrained model (matches the 80S workflow:
  # cryolo_train.py -c config.json -w 0 -g 0 -e 15 --fine_tune)
  aretomo3-preprocess cryolo-train \\
      --source-volumes run003-cmd2-bin6 --target-apix 10.0 \\
      --train-annot cryolo_70S/annot --select-ts training-ts.csv \\
      --output cryolo_70S \\
      --pretrained-weights gmodel_phosnet_202005_N63_c17.h5 \\
      --fine-tune --warmup-epochs 0 --epochs 15 --gpu 0

  # Train fresh (no --fine-tune, no --pretrained-weights)
  aretomo3-preprocess cryolo-train \\
      --train-images cryolo/train_images --train-annot cryolo/train_annot \\
      --output cryolo --epochs 200 --gpu 0
"""
import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

from aretomo3_preprocess.shared.discovery import find_volumes
from aretomo3_preprocess.shared.project_json import update_section, args_to_dict
from aretomo3_preprocess.shared.project_state import resolve_selected_ts
from aretomo3_preprocess.shared.cryolo_stage import stage_at_apix, check_staged_dims

_CRYOLO_TRAIN_BIN = '/mnt/slinky-001/sconnell/local/miniconda3/envs/cryolo/bin/cryolo_train.py'


def add_parser(subparsers):
    p = subparsers.add_parser(
        'cryolo-train',
        help='Train/fine-tune a crYOLO tomogram-picking model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )

    inp = p.add_argument_group('input')
    inp.add_argument('--train-annot', required=True,
                     help='Directory of .cbox training annotations (from import-training-picks)')
    inp.add_argument('--train-images', default=None,
                     help='Directory of training volumes already at the training voxel size '
                          '(alternative to --source-volumes)')
    inp.add_argument('--source-volumes', default=None, metavar='DIR',
                     help='AreTomo3 reconstruction directory; the volumes of the annotated '
                          'TS are resampled to --target-apix and staged in <output>/train_images/')
    inp.add_argument('--vol-suffix', default='',
                     help='Volume suffix for --source-volumes (as in import-training-picks)')
    inp.add_argument('--target-apix', type=float, default=10.0,
                     help='Voxel size (A/px) to train at (with --source-volumes)')
    inp.add_argument('--imod-dir', default=None, help='IMOD install dir (for binvol)')
    inp.add_argument('--select-ts', default=None, metavar='CSV',
                     help='ts-select.csv; train only on this subset of the annotated TS')

    out = p.add_argument_group('output')
    out.add_argument('--output', '-o', required=True,
                     help='Output directory; config.json and the trained model are written here')

    mdl = p.add_argument_group('model')
    mdl.add_argument('--architecture', default='PhosaurusNet')
    mdl.add_argument('--input-size', type=int, default=1024)
    mdl.add_argument('--anchors', type=int, nargs=2, default=[32, 32], metavar=('W', 'H'))
    mdl.add_argument('--max-box-per-image', type=int, default=700)
    mdl.add_argument('--norm', default='STANDARD')
    mdl.add_argument('--filter-cutoff', type=float, default=0.3, metavar='F',
                     help='Low-pass filter cutoff (0-0.5); set 0 to disable filtering')
    mdl.add_argument('--filter-tmp-dir', default='filtered_tmp/',
                     help='Scratch dir for filtered copies (relative to --output)')

    tr = p.add_argument_group('training parameters')
    tr.add_argument('--pretrained-weights', default=None, metavar='PATH',
                    help='Starting weights (.h5); required for --fine-tune')
    tr.add_argument('--fine-tune', action='store_true',
                    help='Fine-tune --pretrained-weights instead of training fresh')
    tr.add_argument('--warmup-epochs', '-w', type=int, default=5,
                    help='crYOLO warmup epochs (cryolo_train.py -w). Use 0 with --fine-tune.')
    tr.add_argument('--epochs', '-e', type=int, default=200)
    tr.add_argument('--train-times', type=int, default=10,
                    help='Augmentation multiplier per training image')
    tr.add_argument('--batch-size', type=int, default=4)
    tr.add_argument('--lr', type=float, default=1e-4)
    tr.add_argument('--object-scale', type=float, default=5.0)
    tr.add_argument('--no-object-scale', type=float, default=1.0)
    tr.add_argument('--coord-scale', type=float, default=1.0)
    tr.add_argument('--class-scale', type=float, default=1.0)

    ctl = p.add_argument_group('run control')
    ctl.add_argument('--gpu', type=int, default=0)
    ctl.add_argument('--cryolo-train-bin', dest='cryolo_train_bin',
                     default=_CRYOLO_TRAIN_BIN,
                     help='Path to crYOLO\'s own cryolo_train.py')
    ctl.add_argument('--dry-run', action='store_true',
                     help='Write config.json and print the command without training')

    p.set_defaults(func=run)
    return p


def run(args):
    train_annot = Path(args.train_annot).resolve()
    out_dir = Path(args.output)
    prefix = '[DRY RUN] ' if args.dry_run else ''

    if bool(args.train_images) == bool(args.source_volumes):
        print('ERROR: give exactly one of --train-images or --source-volumes')
        sys.exit(1)
    if not train_annot.is_dir():
        print(f'ERROR: --train-annot {train_annot} not found')
        sys.exit(1)
    if args.fine_tune and not args.pretrained_weights:
        print('ERROR: --fine-tune requires --pretrained-weights')
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    # annotations (optionally a subset of TS); crYOLO pairs them with images by file stem
    selected_ts = resolve_selected_ts(args.select_ts)
    cboxes = {}
    for f in sorted(train_annot.glob('*.cbox')):
        ts = f.stem.split('_')[0]
        if selected_ts is None or ts in selected_ts:
            cboxes[ts] = f
    if not cboxes:
        print(f'ERROR: no .cbox annotations for the selected TS in {train_annot}')
        sys.exit(1)
    print(f'Training TS: {len(cboxes)}')

    if args.source_volumes:
        src_dir = Path(args.source_volumes)
        if not src_dir.is_dir():
            print(f'ERROR: --source-volumes {src_dir} not found')
            sys.exit(1)
        src_vols = {ts: v for ts, v in find_volumes(src_dir, args.vol_suffix or None)}
        missing = sorted(set(cboxes) - set(src_vols))
        if missing:
            print(f'ERROR: no source volume in {src_dir} for: {" ".join(missing)}')
            sys.exit(1)
        train_images = (out_dir / 'train_images').resolve()
        print(f'{prefix}Staging {len(cboxes)} TS at {args.target_apix:g} A/px -> {train_images}/')
        staged = stage_at_apix([(ts, src_vols[ts]) for ts in sorted(cboxes)],
                               args.target_apix, train_images, args.dry_run, args.imod_dir)
        failed = sorted(set(cboxes) - set(staged))
        if failed:
            print(f'ERROR: staging failed for: {" ".join(failed)}')
            sys.exit(1)
        problems = []
        for ts in sorted(cboxes):
            if staged[ts].stem != cboxes[ts].stem:
                problems.append(f'{ts}: annotation {cboxes[ts].name} does not match '
                                f'staged volume {staged[ts].name}')
            elif not args.dry_run:
                err = check_staged_dims(ts, src_vols[ts], staged[ts], args.target_apix)
                if err:
                    problems.append(err)
        if problems:
            print('ERROR: staged volumes and annotations disagree:')
            for m in problems:
                print(f'  {m}')
            sys.exit(1)
    else:
        train_images = Path(args.train_images).resolve()
        if not train_images.is_dir():
            print(f'ERROR: --train-images {train_images} not found')
            sys.exit(1)
        missing = sorted(ts for ts, f in cboxes.items() if not (train_images / f'{f.stem}.mrc').exists())
        if missing:
            print(f'ERROR: no {{stem}}.mrc in {train_images} for: {" ".join(missing)}')
            sys.exit(1)
        if selected_ts is not None:
            sub_dir = (out_dir / 'train_images').resolve()
            if not args.dry_run:
                sub_dir.mkdir(parents=True, exist_ok=True)
                for ts, f in cboxes.items():
                    link = sub_dir / f'{f.stem}.mrc'
                    if link.is_symlink():
                        link.unlink()
                    link.symlink_to(train_images / f'{f.stem}.mrc')
            train_images = sub_dir

    if selected_ts is not None:
        sub_annot = (out_dir / 'train_annot').resolve()
        if not args.dry_run:
            sub_annot.mkdir(parents=True, exist_ok=True)
            for old in sub_annot.glob('*.cbox'):
                old.unlink()
            for f in cboxes.values():
                (sub_annot / f.name).symlink_to(f)
        train_annot = sub_annot
    saved_weights = out_dir / 'cryolo_model.h5'

    config = {
        'model': {
            'architecture': args.architecture,
            'input_size': args.input_size,
            'anchors': list(args.anchors),
            'max_box_per_image': args.max_box_per_image,
            'norm': args.norm,
            **({'filter': [args.filter_cutoff, args.filter_tmp_dir]}
               if args.filter_cutoff > 0 else {}),
        },
        'train': {
            'train_image_folder': str(train_images),
            'train_annot_folder': str(train_annot),
            'train_times': args.train_times,
            'pretrained_weights': str(Path(args.pretrained_weights).resolve())
                                  if args.pretrained_weights else '',
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'nb_epoch': args.epochs,
            'object_scale': args.object_scale,
            'no_object_scale': args.no_object_scale,
            'coord_scale': args.coord_scale,
            'class_scale': args.class_scale,
            'saved_weights_name': str(saved_weights.resolve()),
            'debug': True,
        },
        'valid': {
            'valid_image_folder': '',
            'valid_annot_folder': '',
            'valid_times': 1,
        },
        'other': {'log_path': 'logs/'},
    }
    config_path = out_dir / 'config.json'
    print(f'{prefix}Writing config -> {config_path}')
    if not args.dry_run:
        config_path.write_text(json.dumps(config, indent=4))

    cmd = [args.cryolo_train_bin, '-c', str(config_path),
           '-w', str(args.warmup_epochs), '-g', str(args.gpu), '-e', str(args.epochs)]
    if args.fine_tune:
        cmd.append('--fine_tune')

    print(f'\n{prefix}crYOLO command:')
    print(f'  $ {" ".join(cmd)}')
    print(f'{prefix}Model checkpoint will be written to: {saved_weights}')

    if args.dry_run:
        return

    if shutil.which(args.cryolo_train_bin) is None and not Path(args.cryolo_train_bin).is_file():
        print(f'ERROR: cryolo_train.py not found: {args.cryolo_train_bin!r}')
        sys.exit(1)

    result = subprocess.run(cmd, cwd=out_dir)
    if result.returncode != 0:
        print(f'ERROR: cryolo_train.py exited with code {result.returncode}')
        sys.exit(result.returncode)

    print(f'\ncrYOLO training complete.')
    print(f'Model: {saved_weights}')
    print(f'\nTo predict with this model:')
    print(f'  aretomo3-preprocess cryolo-predict \\')
    print(f'      --config {config_path} --weights {saved_weights} \\')
    print(f'      --input <cmd2_dir> --output <predict_dir> --gpu {args.gpu}')

    update_section(
        section='cryolo_train',
        values={
            'args': args_to_dict(args),
            'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
            'command': ' '.join(cmd),
            'config_path': str(config_path.resolve()),
            'train_ts': sorted(cboxes),
            'train_images': str(train_images),
            'target_apix': args.target_apix if args.source_volumes else None,
            'model_path': str(saved_weights.resolve()),
        },
        backup_dir=out_dir,
    )
