from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

D_REF_NM = 0.2322
U_REF_NM = 0.0030
LAMBDA_200KV_NM = 0.0025079
NOMINAL_PX_NM = {1_000_000: 0.01443, 800_000: 0.01804, 600_000: 0.02405,
                 500_000: 0.02886, 400_000: 0.03608}


def px_nm(mag):
    return NOMINAL_PX_NM.get(mag, NOMINAL_PX_NM[1_000_000] * 1_000_000 / mag)
