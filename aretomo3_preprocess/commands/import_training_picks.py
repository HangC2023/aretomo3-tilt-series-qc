"""
import-training-picks — convert centered-coordinate picks (pytom's
RELION5-compat star output) into crYOLO tomogram training annotations.

crYOLO trains per z-slice as an independent 2D detector, so each particle
needs a box on every slice through a labeled portion of its physical
extent -- not just the one slice through its center. A pick that is only
labeled on its center slice starves the detector of the off-center,
smaller-cross-section views it will actually see at inference time; a
pick labeled all the way out to the poles (where the cross-section is
nearly zero) spams it with near-empty "positive" examples instead.

This command picks the middle ground by cross-sectional area: for a
sphere of physical radius R, the circular cross-section at a height h
off-center has area pi*(R^2 - h^2), so area(h)/area(0) = 1 - (h/R)^2.
Given --area-fraction f (the minimum fraction of the central
cross-section's area a labeled slice must still have), the half-span is

    z_radius_px = round(R_px * sqrt(1 - f))

with R_px = (--particle-diameter / 2) / --apix. f=0.5 (default) labels
slices out to ~71% of the full radius; f=0.7 stops earlier, at ~55%.
--z-radius-px overrides this calculation outright, for exact
reproduction of a specific past run.

Each particle contributes one row per labeled z-slice to a plain
.coords file (x_center_px y_center_px z_slice_px, array-index
convention, no header -- see cryolo/CoordsIO.py). crYOLO's own
coords2cbox (cryolo_boxmanager_tools.py, part of the `cryolo` conda env)
then converts these into the .cbox annotations cryolo-train consumes,
dropping any particle whose box would run off the tomogram edge.

The voxel coordinates refer to the tomograms crYOLO will be trained on, at
--target-apix (default 10 A/px). --input is the AreTomo3 reconstruction as it
is (e.g. 9.78 A/px at bin 6): nothing is resampled here, only the volume
headers are read and the dimensions of the resampled volume are computed
(shared/cryolo_stage.resampled_dims, the rule IMOD binvol follows). The
annotations are named after the volume crYOLO will see
('<ts>_resampled_Vol.coords/.cbox'); cryolo-train (--source-volumes) and
cryolo-predict do the actual resampling and staging, and cryolo-train checks
that the staged volumes have the dimensions assumed here. If --input already
holds volumes at the target voxel size (e.g. --vol-suffix _resampled),
those are used as they are.

--select-ts restricts the conversion to a subset of tilt series.

Typical usage
-------------
  aretomo3-preprocess import-training-picks \\
      --input run003-cmd2-bin6/ \\
      --star-dir pytom-70S/split --star-suffix _particles.star \\
      --select-ts training-ts.csv \\
      --target-apix 10.0 --particle-diameter 250 --area-fraction 0.5 \\
      --boxsize 32 \\
      --output cryolo_70S
"""
import argparse
import datetime
import math
import shutil
import subprocess
import sys
from pathlib import Path

from aretomo3_preprocess.shared.discovery import find_volumes, mrc_dims, mrc_pixel_size
from aretomo3_preprocess.shared.cryolo_stage import resampled_dims, staged_stem
from aretomo3_preprocess.shared.project_json import update_section, args_to_dict
from aretomo3_preprocess.shared.project_state import resolve_selected_ts

_CRYOLO_TOOLS_BIN = '/mnt/slinky-001/sconnell/local/miniconda3/envs/cryolo/bin/cryolo_boxmanager_tools.py'


def _read_star_particles(star_path):
    import starfile
    df = starfile.read(star_path)
    if hasattr(df, 'keys') and 'particles' in df:
        df = df['particles']
    return df


def _write_coords(df, apix, z_radius_px, nz, ny, nx, out_path):
    rows = []
    for _, row in df.iterrows():
        xA = row['rlnCenteredCoordinateXAngst']
        yA = row['rlnCenteredCoordinateYAngst']
        zA = row['rlnCenteredCoordinateZAngst']
        px = nx / 2 + xA / apix
        py = ny / 2 + yA / apix
        pz_center = round(nz / 2 + zA / apix)
        z_lo = max(0, pz_center - z_radius_px)
        z_hi = min(nz - 1, pz_center + z_radius_px)
        for pz in range(z_lo, z_hi + 1):
            rows.append((px, py, pz))
    with open(out_path, 'w') as f:
        for px, py, pz in rows:
            f.write(f'{px:.3f} {py:.3f} {pz}\n')
    return len(rows)


def add_parser(subparsers):
    p = subparsers.add_parser(
        'import-training-picks',
        help='Convert pytom RELION5-compat picks into crYOLO .coords/.cbox training annotations',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )

    inp = p.add_argument_group('input')
    inp.add_argument('--input', '-i', required=True,
                     help='Directory of tomogram volumes (ts-*_Vol.mrc), e.g. the AreTomo3 '
                          'cmd 2 output; only the headers are read')
    inp.add_argument('--vol-suffix', default='',
                     help='Volume suffix passed to find_volumes (e.g. "_resampled")')
    inp.add_argument('--star-dir', required=True,
                     help='Directory containing per-TS pick star files')
    inp.add_argument('--star-suffix', default='_particles.star',
                     help='Per-TS star filename suffix; file is <ts><star-suffix>')
    inp.add_argument('--select-ts', default=None, metavar='CSV',
                     help='ts-select.csv (ts_name,selected); restricts which TS are converted')

    geo = p.add_argument_group('geometry')
    geo.add_argument('--target-apix', '--apix', dest='apix', type=float, default=10.0,
                     help='Voxel size (A/px) of the tomograms crYOLO will be trained on. '
                          'Volumes in --input at a different voxel size are assumed to be '
                          'resampled to this (by cryolo-train/cryolo-predict)')
    geo.add_argument('--particle-diameter', type=float, required=True, metavar='ANGST',
                     help='Physical particle diameter in Angstrom')
    geo.add_argument('--area-fraction', type=float, default=0.5, metavar='F',
                     help='Minimum retained cross-sectional-area fraction at the '
                          'labeling cutoff (0 < F <= 1); ignored if --z-radius-px is given')
    geo.add_argument('--z-radius-px', type=int, default=None,
                     help='Explicit z half-span override (px), bypassing --area-fraction')
    geo.add_argument('--boxsize', type=int, required=True,
                     help='crYOLO training box size (px), passed to coords2cbox -b')

    out = p.add_argument_group('output')
    out.add_argument('--output', '-o', required=True,
                     help='Output directory; writes coords/ and annot/ subdirectories')

    ctl = p.add_argument_group('run control')
    ctl.add_argument('--cryolo-tools', dest='cryolo_tools_bin',
                     default=_CRYOLO_TOOLS_BIN,
                     help='Path to cryolo_boxmanager_tools.py')
    ctl.add_argument('--dry-run', action='store_true',
                     help='Print planned conversions without writing files')

    p.set_defaults(func=run)
    return p


def run(args):
    in_dir = Path(args.input)
    star_dir = Path(args.star_dir)
    out_dir = Path(args.output)
    prefix = '[DRY RUN] ' if args.dry_run else ''
    sep = '─' * 70

    if not in_dir.is_dir():
        print(f'ERROR: --input {in_dir} not found')
        sys.exit(1)
    if not star_dir.is_dir():
        print(f'ERROR: --star-dir {star_dir} not found')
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

    radius_px = args.particle_diameter / 2.0 / args.apix
    if args.z_radius_px is not None:
        z_radius_px = args.z_radius_px
        print(f'z half-span: {z_radius_px}px (explicit --z-radius-px override; '
              f'full physical radius is {radius_px:.1f}px)')
    else:
        f = args.area_fraction
        if not (0 < f <= 1):
            print(f'ERROR: --area-fraction must be in (0, 1], got {f}')
            sys.exit(1)
        z_radius_px = round(radius_px * math.sqrt(1 - f))
        print(f'z half-span: {z_radius_px}px  '
              f'(area-fraction={f:.2f} of full radius {radius_px:.1f}px, '
              f'retains >= {f*100:.0f}% of the central cross-section)')

    coords_dir = out_dir / 'coords'
    annot_dir = out_dir / 'annot'
    print(sep)
    print(f'{prefix}Converting {len(vols)} TS -> {coords_dir}/')

    if not args.dry_run:
        coords_dir.mkdir(parents=True, exist_ok=True)

    n_particles_total = 0
    n_rows_total = 0
    converted = []
    for ts, vol_path in vols:
        star_path = star_dir / f'{ts}{args.star_suffix}'
        if not star_path.exists():
            star_path = star_dir / ts / f'{ts}{args.star_suffix}'
        if not star_path.exists():
            print(f'  {ts}: SKIP (no star file at {star_dir / f"{ts}{args.star_suffix}"} '
                  f'or {star_path})')
            continue
        df = _read_star_particles(star_path)
        src_apix = mrc_pixel_size(vol_path)
        if src_apix is None:
            print(f'  {ts}: SKIP (cannot read voxel size from {vol_path.name})')
            continue
        src_dims = mrc_dims(vol_path)
        nx, ny, nz = resampled_dims(src_dims, src_apix, args.apix)
        stem = staged_stem(ts, vol_path, src_apix, args.apix)
        out_coords = coords_dir / f'{stem}.coords'
        if (nx, ny, nz) != tuple(src_dims):
            print(f'  {ts}: {src_apix:.3f} -> {args.apix:.3f} A/px, box {tuple(src_dims)} -> '
                  f'{(nx, ny, nz)}')
        if args.dry_run:
            n_rows_est = sum(
                min(nz - 1, round(nz / 2 + row['rlnCenteredCoordinateZAngst'] / args.apix) + z_radius_px)
                - max(0, round(nz / 2 + row['rlnCenteredCoordinateZAngst'] / args.apix) - z_radius_px) + 1
                for _, row in df.iterrows()
            )
            print(f'  {ts}: {len(df)} particles -> ~{n_rows_est} slice-rows -> {out_coords.name} (dry-run)')
            n_particles_total += len(df)
            n_rows_total += n_rows_est
            converted.append(ts)
            continue
        n_rows = _write_coords(df, args.apix, z_radius_px, nz, ny, nx, out_coords)
        print(f'  {ts}: {len(df)} particles -> {n_rows} slice-rows -> {out_coords.name}')
        n_particles_total += len(df)
        n_rows_total += n_rows
        converted.append(ts)

    print(sep)
    print(f'{prefix}Total: {n_particles_total} particles -> {n_rows_total} slice-rows '
          f'across {len(converted)} TS')

    if args.dry_run:
        return

    if not converted:
        print('ERROR: no TS converted, nothing to pass to coords2cbox')
        sys.exit(1)

    if shutil.which(args.cryolo_tools_bin) is None and not Path(args.cryolo_tools_bin).is_file():
        print(f'ERROR: cryolo_boxmanager_tools.py not found: {args.cryolo_tools_bin!r}')
        sys.exit(1)

    annot_dir.mkdir(parents=True, exist_ok=True)
    cmd = [args.cryolo_tools_bin, 'coords2cbox',
           '-i', str(coords_dir), '-b', str(args.boxsize), '-o', str(annot_dir)]
    print(f'\ncoords2cbox command:')
    print(f'  $ {" ".join(cmd)}')
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f'ERROR: coords2cbox exited with code {result.returncode}')
        sys.exit(result.returncode)

    n_cbox = len(list(annot_dir.glob('*.cbox')))
    print(f'\nWrote {n_cbox} .cbox annotation files -> {annot_dir}/')
    print(f'\nTo train on these (cryolo-train resamples/stages the volumes at '
          f'{args.apix:g} A/px and checks their dimensions):')
    print(f'  aretomo3-preprocess cryolo-train \\')
    print(f'      --source-volumes {in_dir} --train-annot {annot_dir} \\')
    print(f'      --target-apix {args.apix:g} --output <model_dir>')

    update_section(
        section='import_training_picks',
        values={
            'args': args_to_dict(args),
            'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
            'z_radius_px': z_radius_px,
            'full_radius_px': radius_px,
            'n_particles': n_particles_total,
            'n_slice_rows': n_rows_total,
            'converted_ts': converted,
            'target_apix': args.apix,
            'coords_dir': str(coords_dir.resolve()),
            'annot_dir': str(annot_dir.resolve()),
        },
        backup_dir=out_dir,
    )
