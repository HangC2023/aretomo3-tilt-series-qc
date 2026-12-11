#!/usr/bin/env python3
"""tomogram_gallery.py -- standard tool for paginated tomogram central-slab
galleries, ordered by any numeric QC metric.

For each tilt series, extracts a central slab from its reconstructed volume
(mean or max projection over a Z-window of the given thickness in Angstrom,
centered on the volume's middle Z), lays panels out in a fixed-size grid,
and paginates across multiple PNGs if needed.

Convention (slab thickness, mean projection) matches
bi30960_6/relion/scripts/plot_membrain_overlay.py's central_slab().

Inputs
------
--metrics-csv       CSV with one row per TS: at minimum a TS-id column, plus
                    whatever columns you want to order/label panels by.
--ts-column         Name of the TS-id column in --metrics-csv (default: ts_name).
--vol-template      Path template with a {ts} placeholder pointing at each
                    TS's reconstructed volume, e.g.
                    "run001-cmd0/{ts}_Vol.mrc". A trailing .mrc/.mrcs/.st
                    on the --ts-column value is stripped before substitution.
--order-by          Column (raw or --derive'd) to sort panels by (ascending
                    unless --descending).
--label-template    Python str.format() template using row dict keys (raw CSV
                    columns, sanitized to valid identifiers: non-alphanumeric
                    characters become "_"; plus any --derive'd columns and
                    "ts" for the TS id). Default: "{ts}  {order_by:.1f}".
--derive            Repeatable "name=expr" pairs computed per row before
                    ordering/labeling, e.g. --derive "thickness_nm=Thickness_Pix*2.325/10".
                    Raw CSV columns are available in expr under their
                    sanitized names.
--apix              Angstrom/pixel of the volumes. If omitted, read from each
                    volume's own MRC header (first TS only; assumes uniform
                    apix across the dataset).
--slab-angstrom     Slab thickness in Angstrom (default: 300).
--projection        "mean" or "max" (default: mean).
--grid ROWS COLS    Panels per page (default: 3 4).
--percentile LO HI  Contrast-stretch percentiles per panel (default: 1 99).
--output-prefix     Output path prefix; pages written as "{prefix}_pageN.png".
--title             Figure title (page number is appended automatically).
--dpi               Output resolution (default: 140).
--descending        Sort descending instead of ascending.
--picks-template    Optional path template with a {ts} placeholder pointing
                    at a RELION5-compat particles STAR file (per-TS,
                    rlnCenteredCoordinateX/Y/ZAngst columns) to overlay as
                    circles. Only picks whose Z falls inside the central
                    slab (same window used for the projection) are drawn.
--circle-diameter-angstrom  Circle diameter in Angstrom for --picks-template
                    overlays (required if --picks-template is given).
--picks-color       Overlay circle color (default: "red").
--picks-conf-column STAR column holding a per-pick confidence/FOM value
                    (e.g. rlnAutopickFigureOfMerit). Only used with
                    --picks-conf-min.
--picks-conf-min    If given (with --picks-conf-column), drop picks whose
                    confidence is below this value before drawing/counting.

Example
-------
python3 tomogram_gallery.py \\
  --metrics-csv run001-cmd0/TiltSeries_Metrics.csv --ts-column Tilt_Series \\
  --vol-template "run001-cmd0/{ts}_Vol.mrc" \\
  --derive "thickness_nm=Thickness_Pix*2.325/10" \\
  --order-by thickness_nm --label-template "{ts}  {thickness_nm:.0f}nm" \\
  --slab-angstrom 300 --grid 3 4 \\
  --output-prefix gallery_central_slab --title "Central 300A slab gallery"
"""
import argparse
import csv
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import mrcfile
import numpy as np

_SANITIZE_RE = re.compile(r"\W+")


def sanitize(name):
    s = _SANITIZE_RE.sub("_", name.strip()).strip("_")
    if s and s[0].isdigit():
        s = "_" + s
    return s


def strip_suffix(ts):
    for suf in (".mrc", ".mrcs", ".st"):
        if ts.endswith(suf):
            return ts[: -len(suf)]
    return ts


def slab_bounds(nz, apix, slab_angstrom):
    half_px = int(round((slab_angstrom / apix) / 2))
    c = nz // 2
    return max(0, c - half_px), min(nz, c + half_px)


def central_slab(data, apix, slab_angstrom, mode):
    lo, hi = slab_bounds(data.shape[0], apix, slab_angstrom)
    sl = data[lo:hi, :, :]
    return sl.max(axis=0) if mode == "max" else sl.mean(axis=0)


def load_picks_in_slab(star_path, apix, nx, ny, nz, slab_angstrom,
                        conf_column=None, conf_min=None):
    """Return [(px, py), ...] in array-index pixel coords for picks whose
    Z (rlnCenteredCoordinateZAngst, centered on the volume middle) falls
    inside the same central-slab Z window used for the projection.
    If conf_column/conf_min are given, picks below conf_min are dropped."""
    import starfile
    df = starfile.read(star_path)
    if hasattr(df, "keys") and "particles" in df:
        df = df["particles"]
    if conf_column is not None and conf_min is not None:
        df = df.loc[df[conf_column] >= conf_min]
    lo, hi = slab_bounds(nz, apix, slab_angstrom)
    pts = []
    for _, row in df.iterrows():
        pz = nz / 2 + row["rlnCenteredCoordinateZAngst"] / apix
        if not (lo <= pz < hi):
            continue
        px = nx / 2 + row["rlnCenteredCoordinateXAngst"] / apix
        py = ny / 2 + row["rlnCenteredCoordinateYAngst"] / apix
        pts.append((px, py))
    return pts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metrics-csv", required=True)
    p.add_argument("--ts-column", default="ts_name")
    p.add_argument("--vol-template", required=True, help='e.g. "run001-cmd0/{ts}_Vol.mrc"')
    p.add_argument("--order-by", required=True)
    p.add_argument("--label-template", default="{ts}  {order_by:.1f}")
    p.add_argument("--derive", action="append", default=[], metavar="name=expr")
    p.add_argument("--apix", type=float, default=None)
    p.add_argument("--slab-angstrom", type=float, default=300.0)
    p.add_argument("--projection", choices=["mean", "max"], default="mean")
    p.add_argument("--grid", nargs=2, type=int, default=[3, 4], metavar=("ROWS", "COLS"))
    p.add_argument("--percentile", nargs=2, type=float, default=[1.0, 99.0], metavar=("LO", "HI"))
    p.add_argument("--output-prefix", required=True)
    p.add_argument("--title", default="Tomogram gallery")
    p.add_argument("--dpi", type=int, default=140)
    p.add_argument("--descending", action="store_true")
    p.add_argument("--picks-template", default=None, help='e.g. "relion_import/{ts}_cryolo.star"')
    p.add_argument("--circle-diameter-angstrom", type=float, default=None)
    p.add_argument("--picks-color", default="red")
    p.add_argument("--picks-conf-column", default=None)
    p.add_argument("--picks-conf-min", type=float, default=None)
    args = p.parse_args()
    if args.picks_template and args.circle_diameter_angstrom is None:
        raise SystemExit("--circle-diameter-angstrom is required with --picks-template")

    raw_rows = list(csv.DictReader(open(args.metrics_csv)))
    if not raw_rows:
        raise SystemExit(f"no rows found in {args.metrics_csv}")

    sanitized_fields = {k: sanitize(k) for k in raw_rows[0].keys()}

    rows = []
    for raw in raw_rows:
        row = {sanitized_fields[k]: v for k, v in raw.items()}
        ts_raw = raw[args.ts_column]
        row["ts"] = strip_suffix(ts_raw)
        ns = {}
        for k, v in row.items():
            if k == "ts":
                continue
            try:
                ns[k] = float(v)
            except (TypeError, ValueError):
                ns[k] = v
        for expr in args.derive:
            name, _, code = expr.partition("=")
            row[name.strip()] = eval(code, {"__builtins__": {}}, ns)
            ns[name.strip()] = row[name.strip()]
        row["order_by"] = row.get(args.order_by, ns.get(args.order_by))
        if row["order_by"] is None:
            raise SystemExit(f"--order-by column '{args.order_by}' not found (available: {list(row.keys())})")
        rows.append(row)

    rows.sort(key=lambda r: r["order_by"], reverse=args.descending)

    nrows, ncols = args.grid
    per_page = nrows * ncols
    n_pages = (len(rows) + per_page - 1) // per_page
    lo_pct, hi_pct = args.percentile

    apix = args.apix
    for page in range(n_pages):
        chunk = rows[page * per_page:(page + 1) * per_page]
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.4, nrows * 3.4))
        axes = np.atleast_1d(axes).flatten()
        for ax, row in zip(axes, chunk):
            vol_path = args.vol_template.format(ts=row["ts"])
            with mrcfile.mmap(vol_path, mode="r", permissive=True) as mrc:
                this_apix = apix if apix is not None else float(mrc.voxel_size.x)
                nz, ny, nx = mrc.data.shape
                img = central_slab(mrc.data, this_apix, args.slab_angstrom, args.projection).astype(np.float32)
            vmin, vmax = np.percentile(img, [lo_pct, hi_pct])
            ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
            if args.picks_template:
                star_path = args.picks_template.format(ts=row["ts"])
                if pathlib.Path(star_path).exists():
                    pts = load_picks_in_slab(star_path, this_apix, nx, ny, nz, args.slab_angstrom,
                                              conf_column=args.picks_conf_column,
                                              conf_min=args.picks_conf_min)
                    radius_px = (args.circle_diameter_angstrom / 2.0) / this_apix
                    for px, py in pts:
                        ax.add_patch(Circle((px, py), radius_px, fill=False,
                                             edgecolor=args.picks_color, linewidth=0.8))
                    ax.text(0.02, 0.02, f"n={len(pts)}", color=args.picks_color, fontsize=7,
                            transform=ax.transAxes, va="bottom", ha="left")
            ax.set_title(args.label_template.format(**row), fontsize=9)
            ax.axis("off")
        for ax in axes[len(chunk):]:
            ax.axis("off")
        fig.suptitle(f"{args.title} — page {page + 1}/{n_pages}", fontsize=12)
        fig.tight_layout()
        out = f"{args.output_prefix}_page{page + 1}.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("saved:", out)


if __name__ == "__main__":
    main()
