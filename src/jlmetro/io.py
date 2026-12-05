import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .constants import px_nm


def all_meta():
    filename = os.environ.get("JL_METRO_RAW_MANIFEST")
    if not filename or not Path(filename).is_file():
        raise FileNotFoundError(
            "This step requires authorized TIFF inputs. Set JL_METRO_RAW_MANIFEST to a local manifest CSV."
        )
    manifest = Path(filename)
    rows = []
    required = {"path", "group", "pos", "mag", "seq"}
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing local manifest columns: {', '.join(sorted(missing))}")
        for row in reader:
            magnification = float(row["mag"])
            rows.append(dict(
                path=str(manifest.parent / row["path"]),
                group=row["group"],
                pos=int(row["pos"]),
                mag=magnification,
                seq=int(row["seq"]),
                px_nm=float(row.get("px_nm") or px_nm(magnification)),
                exp_ms=float(row.get("exp_ms") or 0),
                frames=int(row.get("frames") or 0),
                drift=_flag(row, "drift"),
                defocus_nm=float(row.get("defocus_nm") or "nan"),
                deconv=_flag(row, "deconv"),
                double_deconv=_flag(row, "double_deconv"),
            ))
    if not rows:
        raise ValueError("The local TIFF manifest has no data rows.")
    return rows


def _flag(row, key):
    return (row.get(key) or "").lower() in ("true", "1", "yes")


def load(path):
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.float64)


def select(metas, group=None, mag=None):
    out = metas
    if group is not None:
        groups = {group} if isinstance(group, str) else set(group)
        out = [m for m in out if m["group"] in groups]
    if mag is not None:
        mags = {mag} if np.isscalar(mag) else set(mag)
        out = [m for m in out if m["mag"] in mags]
    return sorted(out, key=lambda m: (m["group"], -m["mag"], m["pos"], m["seq"]))
