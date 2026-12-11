"""
Shared voxel-size staging helpers for the crYOLO commands
(import-training-picks, cryolo-train, cryolo-predict).

crYOLO is trained and run on tomograms at one fixed voxel size (10 A/px for
the 70S/80S ribosome models). The reconstructions from AreTomo3 are at
whatever --at-bin gave (e.g. 9.78 A/px at bin 6), so they are resampled with
IMOD binvol first -- the same resampling pytom uses (pytom_match.
_ensure_voxel_size): the resampled copy '<ts>_resampled_Vol.mrc' is stored
NEXT TO the source tomogram (durable project data) and symlinked into a
staging directory.

import-training-picks only needs the *dimensions* of that resampled volume
(to turn centred Angstrom coordinates into voxel coordinates), so it uses
resampled_dims() instead of resampling anything; cryolo-train and
cryolo-predict do the real staging with stage_at_apix().
"""
import math
from pathlib import Path

from aretomo3_preprocess.shared.discovery import mrc_dims, mrc_pixel_size

APIX_TOL = 0.01  # A/px; same tolerance pytom_match uses for "already at target"
RESAMPLED_SUFFIX = '_resampled'


def at_target_apix(apix, target_apix):
    """True if a volume of voxel size `apix` needs no resampling."""
    return apix is not None and abs(apix - target_apix) <= APIX_TOL


def resampled_dims(dims, src_apix, target_apix):
    """(nx, ny, nz) of the volume IMOD binvol writes when resampling from
    src_apix to target_apix.

    binvol is called with -binning {target/src:.6f} and writes
    floor(n / factor) voxels per axis. Checked on real data: a
    (682, 960, 340) volume at 9.78 A/px resampled to 10 A/px gives
    (666, 938, 332). Returns `dims` unchanged if no resampling is needed."""
    dims = tuple(int(n) for n in dims)
    if at_target_apix(src_apix, target_apix):
        return dims
    factor = float(f'{target_apix / src_apix:.6f}')
    return tuple(int(math.floor(n / factor + 1e-9)) for n in dims)


def staged_stem(ts, vol_path, src_apix, target_apix):
    """File stem (no extension) of the volume crYOLO will see for this TS:
    the source volume itself if it is already at target_apix, otherwise
    '<ts>_resampled_Vol' (the name pytom_match._ensure_voxel_size gives it).
    crYOLO pairs images and annotations by stem, so annotations written for
    this TS must use the same stem."""
    if at_target_apix(src_apix, target_apix):
        return Path(vol_path).stem
    return f'{ts}{RESAMPLED_SUFFIX}_Vol'


def stage_at_apix(vols, target_apix, staged_dir, dry_run=False, imod_dir=None):
    """Make every volume available in `staged_dir` at target_apix.

    vols: [(ts, source_volume_path)]. Volumes not at target_apix are resampled
    via pytom_match._ensure_voxel_size (copy stored next to the source,
    reused if it already exists); volumes already at target_apix are
    symlinked in as they are. Returns {ts: path in staged_dir}; TS whose
    resampling failed are reported and left out.
    """
    from aretomo3_preprocess.commands.pytom_match import _ensure_voxel_size

    staged_dir = Path(staged_dir)
    if not dry_run:
        staged_dir.mkdir(parents=True, exist_ok=True)
    staged = {}
    for ts, vol in vols:
        out = _ensure_voxel_size(vol, ts, target_apix, staged_dir, dry_run,
                                 imod_bin_dir=imod_dir)
        if out is None:
            print(f'  {ts}: SKIP (resample to {target_apix:.2f} A/px failed)')
            continue
        out = Path(out)
        if out.parent.resolve() != staged_dir.resolve():
            # already at target voxel size: _ensure_voxel_size hands back the
            # original path, so link it in under its own name
            link = staged_dir / out.name
            if not dry_run:
                if link.is_symlink():
                    link.unlink()
                if not link.exists():
                    link.symlink_to(out.resolve())
            out = link
        staged[ts] = out
    return staged


def check_staged_dims(ts, source_vol, staged_vol, target_apix):
    """Compare the real dimensions of a staged volume with those
    import-training-picks assumed (resampled_dims of the source). Returns an
    error string, or None if they agree."""
    src_apix = mrc_pixel_size(source_vol)
    expected = resampled_dims(mrc_dims(source_vol), src_apix, target_apix)
    actual = tuple(mrc_dims(staged_vol))
    if expected != actual:
        return (f'{ts}: staged volume is {actual} but the training coordinates '
                f'assume {expected} (voxel coordinates would be off); '
                f'delete {Path(staged_vol).resolve()} and re-run, or re-run '
                f'import-training-picks on the staged volumes')
    return None
