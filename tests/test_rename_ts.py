"""
Tests for rename-ts's symlink-collision handling.

Was an uncaught FileExistsError raised mid-loop -- a raw traceback instead
of the clean sys.exit(1) every other failure mode in this file uses, and
worse, it could leave orphan symlinks on disk (created before the crash)
with no project.json record of them, since update_section() only runs
after the whole loop completes. Fixed with a pre-flight scan that checks
every target path before creating any symlink.

Synthetic fixtures (no mounted data required) so these always run.
"""
import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from aretomo3_preprocess.shared import project_json as pj
from aretomo3_preprocess.commands.rename_ts import run


def _args(input_dir, start=1, digits=None, dry_run=False, pattern='*.mdoc'):
    return argparse.Namespace(input=str(input_dir), start=start, digits=digits,
                              dry_run=dry_run, pattern=pattern)


def _make_mdocs(in_dir: Path, names):
    for name in names:
        (in_dir / name).write_text('dummy mdoc content\n')


@pytest.fixture
def isolated_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_basic_symlink_creation(isolated_project):
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc', 'Position_2.mdoc'])

    run(_args(in_dir))

    assert (in_dir / 'ts-1.mdoc').is_symlink()
    assert (in_dir / 'ts-2.mdoc').is_symlink()
    grids = pj.load().get('rename_ts', {}).get('grids', {})
    assert grids['1']['n_symlinks'] == 2


def test_collision_exits_cleanly_no_partial_symlinks(isolated_project, capsys):
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc', 'Position_2.mdoc', 'Position_3.mdoc'])

    # Pre-create a colliding target for the SECOND planned symlink (ts-2.mdoc)
    # -- simulates a partially-completed prior run at --start 1.
    # (points at an unrelated file, so Position_2 itself is NOT 'already linked')
    (in_dir / 'stale.txt').write_text('x')
    (in_dir / 'ts-2.mdoc').symlink_to((in_dir / 'stale.txt').resolve())

    with pytest.raises(SystemExit) as exc_info:
        run(_args(in_dir, start=1))
    assert exc_info.value.code == 1

    # No new symlinks created for ts-1/ts-3 -- the pre-flight check aborts
    # before creating anything, not partway through.
    assert not (in_dir / 'ts-1.mdoc').exists()
    assert not (in_dir / 'ts-3.mdoc').exists()

    # project.json was never touched -- no grid recorded.
    assert pj.load().get('rename_ts', {}) == {}

    err = capsys.readouterr().out
    assert 'ts-2.mdoc' in err
    assert '--start' in err


def test_collision_message_lists_all_conflicts(isolated_project, capsys):
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc', 'Position_2.mdoc'])
    (in_dir / 'stale.txt').write_text('x')
    (in_dir / 'ts-1.mdoc').symlink_to((in_dir / 'stale.txt').resolve())
    (in_dir / 'ts-2.mdoc').symlink_to((in_dir / 'stale.txt').resolve())

    with pytest.raises(SystemExit):
        run(_args(in_dir, start=1))

    out = capsys.readouterr().out
    assert 'ts-1.mdoc' in out
    assert 'ts-2.mdoc' in out
    assert '2 target path(s)' in out


def test_no_collision_past_start_succeeds(isolated_project):
    """Adjusting --start past the existing symlinks (the fix's own advice)
    actually resolves the collision."""
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc', 'Position_2.mdoc'])
    (in_dir / 'ts-1.mdoc').symlink_to((in_dir / 'Position_1.mdoc').resolve())

    # Position_1 is already linked (ts-1) so it is skipped; only Position_2 is new.
    run(_args(in_dir, start=5))

    assert (in_dir / 'ts-5.mdoc').resolve().name == 'Position_2.mdoc'
    assert not (in_dir / 'ts-6.mdoc').exists()


def test_dry_run_does_not_check_or_create(isolated_project):
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc'])
    (in_dir / 'stale.txt').write_text('x')
    (in_dir / 'ts-1.mdoc').symlink_to((in_dir / 'stale.txt').resolve())

    # dry-run must not raise/exit even though ts-1.mdoc already exists --
    # it never touches disk.
    run(_args(in_dir, start=1, dry_run=True))
    assert pj.load().get('rename_ts', {}) == {}


# ─────────────────────────────────────────────────────────────────────────────
# Cross-grid zero-pad width consistency
# ─────────────────────────────────────────────────────────────────────────────

def test_second_grid_reuses_established_width_even_if_narrower_would_fit(isolated_project):
    """Grid 1: 150 files -> 3 digits (ts-001..ts-150). Grid 2 (separate
    dir, --start continuing from 151): only 5 more files, whose own
    auto-detected width would be 3 anyway here -- but the real point is
    grid 2 must READ and reuse grid 1's established width, not recompute
    independently."""
    grid1_dir = isolated_project / 'grid1'
    grid1_dir.mkdir()
    _make_mdocs(grid1_dir, [f'Position_{i}.mdoc' for i in range(1, 151)])
    run(_args(grid1_dir, start=1))
    assert (grid1_dir / 'ts-001.mdoc').is_symlink()

    grid2_dir = isolated_project / 'grid2'
    grid2_dir.mkdir()
    _make_mdocs(grid2_dir, ['Position_A.mdoc', 'Position_B.mdoc'])
    run(_args(grid2_dir, start=151))

    # 3-digit width carried over, not recomputed as a narrower value.
    assert (grid2_dir / 'ts-151.mdoc').is_symlink()
    assert (grid2_dir / 'ts-152.mdoc').is_symlink()
    grids = pj.load()['rename_ts']['grids']
    assert grids['2']['digits'] == 3


def test_second_smaller_grid_at_start_1_does_not_silently_narrow(isolated_project, capsys):
    """The exact scenario the audit flagged: a second, SMALLER grid
    (--start defaulting back to a low number) would auto-detect a
    narrower digit width than the established one if computed in
    isolation -- must reuse the established (wider) width instead."""
    grid1_dir = isolated_project / 'grid1'
    grid1_dir.mkdir()
    _make_mdocs(grid1_dir, [f'Position_{i}.mdoc' for i in range(1, 101)])
    run(_args(grid1_dir, start=1))  # 100 files -> 3 digits, ts-001..ts-100

    grid2_dir = isolated_project / 'grid2'
    grid2_dir.mkdir()
    _make_mdocs(grid2_dir, ['Position_A.mdoc'])
    # In isolation this single file would auto-detect to 1 digit (ts-1).
    run(_args(grid2_dir, start=1))

    assert (grid2_dir / 'ts-001.mdoc').is_symlink()
    assert not (grid2_dir / 'ts-1.mdoc').exists()


def test_grid_needing_more_digits_widens_with_warning(isolated_project, capsys):
    grid1_dir = isolated_project / 'grid1'
    grid1_dir.mkdir()
    _make_mdocs(grid1_dir, ['Position_1.mdoc', 'Position_2.mdoc'])
    run(_args(grid1_dir, start=1, digits=2))  # force 2 digits: ts-01, ts-02

    grid2_dir = isolated_project / 'grid2'
    grid2_dir.mkdir()
    _make_mdocs(grid2_dir, [f'Position_{i}.mdoc' for i in range(1, 51)])
    run(_args(grid2_dir, start=100))  # needs 3 digits (up to ts-149)

    assert (grid2_dir / 'ts-100.mdoc').is_symlink()
    out = capsys.readouterr().out
    assert 'WARNING' in out and 'wider' in out


def test_explicit_digits_always_wins(isolated_project):
    grid1_dir = isolated_project / 'grid1'
    grid1_dir.mkdir()
    _make_mdocs(grid1_dir, [f'Position_{i}.mdoc' for i in range(1, 151)])
    run(_args(grid1_dir, start=1))  # established width: 3

    grid2_dir = isolated_project / 'grid2'
    grid2_dir.mkdir()
    _make_mdocs(grid2_dir, ['Position_A.mdoc'])
    run(_args(grid2_dir, start=200, digits=5))  # explicit override

    assert (grid2_dir / 'ts-00200.mdoc').is_symlink()


def test_pattern_selects_only_matching_mdocs(isolated_project):
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc', 'S2-Position_1.mdoc', 'S2-Position_2.mdoc'])

    run(_args(in_dir, start=10, pattern='S2-*.mdoc'))

    links = sorted(p.name for p in in_dir.glob('ts-*.mdoc'))
    assert links == ['ts-10.mdoc', 'ts-11.mdoc']
    assert (in_dir / 'ts-10.mdoc').resolve().name == 'S2-Position_1.mdoc'


def test_second_session_in_same_folder_skips_already_linked(isolated_project, capsys):
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc', 'Position_2.mdoc'])
    run(_args(in_dir, start=1))                       # grid 1
    _make_mdocs(in_dir, ['S2-Position_1.mdoc', 'S2-Position_2.mdoc', 'S2-Position_3.mdoc'])

    # Even WITHOUT a pattern, grid 1's originals must not be re-linked
    run(_args(in_dir, start=3))                       # grid 2

    assert (in_dir / 'ts-3.mdoc').resolve().name == 'S2-Position_1.mdoc'
    assert (in_dir / 'ts-5.mdoc').resolve().name == 'S2-Position_3.mdoc'
    assert len(list(in_dir.glob('ts-*.mdoc'))) == 5
    proj = pj.load()['rename_ts']
    assert proj['ts_to_grid']['ts-1'] == 1 and proj['ts_to_grid']['ts-3'] == 2
    assert 'Skipping 2 mdoc(s) already linked' in capsys.readouterr().out


def test_rerun_with_nothing_new_exits_cleanly(isolated_project, capsys):
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc'])
    run(_args(in_dir))
    with pytest.raises(SystemExit) as e:
        run(_args(in_dir, start=2))
    assert e.value.code == 1
    assert len(list(in_dir.glob('ts-*.mdoc'))) == 1


def test_pattern_matching_nothing_exits(isolated_project):
    in_dir = isolated_project / 'frames'
    in_dir.mkdir()
    _make_mdocs(in_dir, ['Position_1.mdoc'])
    with pytest.raises(SystemExit):
        run(_args(in_dir, pattern='S2-*.mdoc'))
    assert not list(in_dir.glob('ts-*.mdoc'))
