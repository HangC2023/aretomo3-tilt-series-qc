"""analyse reports the median Alpha0 from TiltSeries_Metrics.csv (AreTomo3's
own estimate), separate from the .aln AlphaOffset (what the run applied)."""
from aretomo3_preprocess.commands.analyse import _median_alpha0

HEADER = ("Tilt_Series,Thickness(Pix),Tilt_Axis,Global_Shift(Pix),Bad_Patch_Low,"
          "Bad_Patch_All,Defocus(A),ExtPhase(Deg),CTF_Res(A),CTF_Score,DF_Hand,"
          "Pix_Size(A),Cs(nm),Kv,Alpha0,Beta0\n")


def _row(name, alpha0):
    return (f"{name}.mrc,   1780,  86.00,   400.00,  0.00, 0.00,  20000.0,   0.0,"
            f"  9.00,  0.1500, 1,  1.63, 2.7, 300, {alpha0}, 3.0\n")


def test_median_of_alpha0_column(tmp_path):
    (tmp_path / "TiltSeries_Metrics.csv").write_text(
        HEADER + _row("ts-173", 15.5) + _row("ts-174", 12.4) + _row("ts-175", 22.8))
    assert _median_alpha0(tmp_path) == (15.5, 3)


def test_missing_file_gives_none(tmp_path):
    assert _median_alpha0(tmp_path) == (None, 0)


def test_torn_last_line_ignored(tmp_path):
    (tmp_path / "TiltSeries_Metrics.csv").write_text(
        HEADER + _row("ts-173", 10.0) + "ts-174.mrc,  1780,  86.0")
    assert _median_alpha0(tmp_path) == (10.0, 1)
