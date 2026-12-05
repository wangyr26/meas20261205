import csv
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from certificate_input import certificate_statistics
from jlmetro.constants import ROOT as REPO
ROOT = P1

CFG_PATH = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "configs/E6.yaml")


def read_csv(p):
    with open(ROOT / p) as f:
        return list(csv.DictReader(f))


def shortest(x, p=0.95):
    x = np.sort(x)
    m = int(np.floor(p * len(x)))
    w = x[m:] - x[:len(x) - m]
    i = int(np.argmin(w))
    return float(x[i]), float(x[i + m])


def draw(c, n, rng):
    if c["dist"] == "normal":
        return rng.normal(0, c["u"], n)
    if c["dist"] == "rect":
        return rng.uniform(-c["a"], c["a"], n)
    if c["dist"] == "t":
        return c["scale"] * rng.standard_t(c["nu"], n)
    raise ValueError(c["dist"])


def comp(dist, u_pct=None, a_pct=None, nu=np.inf, scale_pct=None, source=""):
    if dist == "rect":
        return dict(dist="rect", a=a_pct / 100, u=a_pct / 100 / np.sqrt(3), nu=np.inf, source=source)
    if dist == "t":
        return dict(dist="t", scale=scale_pct / 100, u=scale_pct / 100, nu=nu, source=source)
    return dict(dist="normal", u=u_pct / 100, nu=np.inf, source=source)


def gum(K, comps):
    u = np.sqrt(sum(c["u"] ** 2 for c in comps.values()))
    nu_eff = u ** 4 / sum(c["u"] ** 4 / c["nu"] for c in comps.values() if np.isfinite(c["nu"])) \
        if any(np.isfinite(c["nu"]) for c in comps.values()) else np.inf
    k = float(stats.t.ppf(0.975, nu_eff)) if np.isfinite(nu_eff) else 1.959964
    return dict(K=K, u_rel_pct=100 * u, nu_eff=float(nu_eff), k=k, U_rel_pct=100 * k * u,
                lo=K * (1 - k * u), hi=K * (1 + k * u))


def mc(K, comps, n, rng):
    num = np.ones(n)
    den = np.ones(n)
    for name, c in comps.items():
        e = draw(c, n, rng)
        if name == "d_ref":
            num *= 1 + e
        else:
            den *= 1 + e
    k = K * num / den
    lo, hi = shortest(k)
    return dict(mc_mean=float(k.mean()), mc_sd_rel_pct=100 * float(k.std() / K), mc_lo=lo, mc_hi=hi)


def main():
    cfg = yaml.safe_load(open(CFG_PATH))
    C, I = cfg["components"], cfg["inputs"]
    rng = np.random.default_rng(cfg["seed"])
    e1 = yaml.safe_load(open(ROOT / I["e1_config"]))
    d_ref = e1["certificate"]["d_ref_nm"]
    per_mag = {int(r["mag_k"]): r for r in read_csv(I["e1_per_mag"])}
    certificate = certificate_statistics(ROOT / I["e1_cert"], per_mag)
    var = read_csv(I["e1_variants"])
    vsel = C["sel"]["variant"]
    rows, comps_out, comp_rows = [], [], []
    for mk in sorted(per_mag, reverse=True):
        pm = per_mag[mk]
        d_auto = float(pm["d_auto_nm"])
        n_img = int(pm["n_img"])
        d_cert, s_cert = certificate[mk]
        sel = [r for r in var if r["est"] == vsel[0] and float(r["qmin"]) == vsel[1]
               and (r["top_tertile"] == "True") == vsel[2] and int(r["mag_k"]) == mk][0]
        a_sel = abs(float(sel["shift_vs_primary_pct"]))
        B = {
            "d_ref": comp("normal", u_pct=C["d_ref"]["u_pct"], source=C["d_ref"]["source"]),
            "ctf": comp("rect", a_pct=C["ctf"]["halfwidth_pct"], source=C["ctf"]["source"]),
            "vendor": comp("rect", a_pct=C["vendor"]["halfwidth_pct"], source=C["vendor"]["source"]),
            "temp": comp("rect", a_pct=C["temp"]["halfwidth_pct"], source=C["temp"]["source"]),
        }
        rep_auto = comp("t", scale_pct=100 * float(pm["u_rep_nm"]) / d_auto, nu=n_img - 1,
                        source=f"s_img/sqrt({n_img}), nu={n_img - 1}")
        rep_cert = comp("t", scale_pct=100 * s_cert / np.sqrt(3) / d_cert, nu=2, source="s/sqrt(3), nu=2")
        est = comp("rect", a_pct=C["est"]["halfwidth_pct"], source=C["est"]["source"])
        selc = comp("rect", a_pct=a_sel, source=f"{C['sel']['source']}: {float(sel['shift_vs_primary_pct']):+.3f} %")
        ctfp = comp("rect", a_pct=C["ctf_protocol"]["halfwidth_pct"], source=C["ctf_protocol"]["source"])
        budgets = {
            "cert_own": (d_ref / d_cert, {"d_ref": B["d_ref"], "rep_cert": rep_cert}),
            "cert_full": (d_ref / d_cert, {"d_ref": B["d_ref"], "rep_cert": rep_cert, "ctf": B["ctf"],
                                           "ctf_protocol": ctfp, "vendor": B["vendor"], "temp": B["temp"]}),
            "auto": (d_ref / d_auto, {"d_ref": B["d_ref"], "rep_auto": rep_auto, "est": est, "sel": selc,
                                      "ctf": B["ctf"], "vendor": B["vendor"], "temp": B["temp"]}),
        }
        for name, (K, cs) in budgets.items():
            g = gum(K, cs)
            m = mc(K, cs, cfg["n_mc"], rng)
            rows.append(dict(mag_k=mk, budget=name, **g, **m,
                             mc_vs_gum_lo_pct=100 * (m["mc_lo"] / g["lo"] - 1),
                             mc_vs_gum_hi_pct=100 * (m["mc_hi"] / g["hi"] - 1)))
            for cn, c in cs.items():
                comp_rows.append(dict(mag_k=mk, budget=name, component=cn, dist=c["dist"],
                                      u_rel_pct=100 * c["u"], nu=c["nu"], source=c["source"]))
        diff = 100 * (np.log(d_ref / d_auto) - np.log(d_ref / d_cert))
        nonshared = {"rep_auto": rep_auto, "rep_cert": rep_cert, "est": est, "sel": selc, "ctf_protocol": ctfp}
        u_d = np.sqrt(sum(c["u"] ** 2 for c in nonshared.values())) * 100
        u_meas_only = np.sqrt(rep_auto["u"] ** 2 + rep_cert["u"] ** 2 + est["u"] ** 2) * 100
        comps_out.append(dict(mag_k=mk, K_auto=d_ref / d_auto, K_cert=d_ref / d_cert, diff_lnK_pct=diff,
                              u_diff_pct=u_d, En_full=diff / (2 * u_d), u_diff_meas_only_pct=u_meas_only,
                              En_meas_only=diff / (2 * u_meas_only),
                              unexplained_pct=float(np.sign(diff) * max(0.0, abs(diff) - 2 * u_d))))
    out = ROOT / cfg.get("out", "results/E6")
    out.mkdir(parents=True, exist_ok=True)
    for name, rr in (("budgets.csv", rows), ("components.csv", comp_rows), ("comparison.csv", comps_out)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    from jlmetro.runmeta import write_meta
    write_meta(out, CFG_PATH, cfg["seed"])
    for r in rows:
        print(f"{r['mag_k']}k {r['budget']:9s} K={r['K']:.4f} u={r['u_rel_pct']:.3f}% nu_eff={r['nu_eff']:.0f} "
              f"k={r['k']:.2f} U={r['U_rel_pct']:.3f}% [{r['lo']:.4f},{r['hi']:.4f}] MC [{r['mc_lo']:.4f},{r['mc_hi']:.4f}]")
    for r in comps_out:
        print(f"{r['mag_k']}k K_auto/K_cert {r['diff_lnK_pct']:+.3f}%  u_diff {r['u_diff_pct']:.3f}%  "
              f"E_n {r['En_full']:.2f} (meas-only {r['En_meas_only']:.2f})")


if __name__ == "__main__":
    main()
