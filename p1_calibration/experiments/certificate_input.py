import csv
import math
import os
import statistics
from pathlib import Path

import yaml


def private_readings(set_name, mags):
    filename = os.environ.get("JL_METRO_CERTIFICATE_READINGS")
    if not filename:
        return None
    contents = yaml.safe_load(Path(filename).read_text(encoding="utf-8")) or {}
    if set_name not in contents:
        raise ValueError(f"JL_METRO_CERTIFICATE_READINGS needs a {set_name} section.")
    readings = {}
    for mag in mags:
        values = contents[set_name].get(f"{mag}k")
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"Expected three certificate readings in nm for {set_name}, {mag}k.")
        spacings = [float(value) for value in values]
        if not all(math.isfinite(value) and value > 0 for value in spacings):
            raise ValueError(f"Certificate readings must be positive and finite for {set_name}, {mag}k.")
        readings[mag] = spacings
    return readings


def certificate_statistics(summary_csv, mags, readings=None):
    if readings is not None:
        return {mag: (statistics.mean(values), statistics.stdev(values)) for mag, values in readings.items()}
    if not summary_csv.is_file():
        raise FileNotFoundError("Provide the derived certificate summary CSV or set JL_METRO_CERTIFICATE_READINGS.")
    with summary_csv.open(encoding="utf-8", newline="") as handle:
        rows = {int(row["mag_k"]): row for row in csv.DictReader(handle)}
    return {mag: (float(rows[mag]["d_cert_nm"]), float(rows[mag]["U_cert_meas_nm"]) * math.sqrt(3) / 2)
            for mag in mags}
