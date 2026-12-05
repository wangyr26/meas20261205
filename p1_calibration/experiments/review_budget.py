import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from jlmetro.runmeta import write_meta
from review_common import read_csv, write_csv

CFG_PATH = P1 / "configs/E_review_round1.yaml"


def gum(comps):
    var = sum(c["u"] ** 2 for c in comps.values())
    denom = sum(c["u"] ** 4 / c["nu"] for c in comps.values() if np.isfinite(c["nu"]))
    nu = var ** 2 / denom if denom > 0 else np.inf
    factor = float(stats.t.ppf(0.975, nu))
    return dict(u_pct=np.sqrt(var), effective_df=nu, coverage_factor=factor, U_pct=factor * np.sqrt(var))


def draw(c, n, rng, family):
    if c["dist"] == "rect":
        return rng.uniform(-np.sqrt(3) * c["u"], np.sqrt(3) * c["u"], n)
    if c["dist"] == "arcsine":
        amp = np.sqrt(2.0) * c["u"]
        return amp * np.cos(rng.uniform(0.0, 2.0 * np.pi, n))
    if c["dist"] == "t" and family == "student":
        return c["u"] * rng.standard_t(c["nu"], n)
    return rng.normal(0, c["u"], n)


def quantiles(x):
    lo, hi = np.quantile(x, [0.025, 0.975])
    a = np.quantile(x[:len(x)//2], [0.025, 0.975])
    b = np.quantile(x[len(x)//2:], [0.025, 0.975])
    return dict(lo=float(lo), hi=float(hi), half_sample_endpoint_difference=float(np.max(np.abs(a - b))))


def ratio_errors(auto_sd, cert_sd, rho, extras, n, rng, family="normal", auto_df=None, cert_df=2):
    if family == "student":
        if rho != 0:
            raise ValueError("Pearson correlation is undefined for t_2; use independent Student sensitivity")
        a = auto_sd * rng.standard_t(auto_df, n)
        b = cert_sd * rng.standard_t(cert_df, n)
    else:
        za, zb = rng.normal(size=(2, n))
        a = auto_sd * za
        b = cert_sd * (rho * za + np.sqrt(max(0, 1 - rho ** 2)) * zb)
    err = -a + b
    for c in extras.values():
        err += draw(c, n, rng, family)
    return err


def main():
    started = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    C = cfg["budget"]
    rng = np.random.default_rng(cfg["seed"])
    n = C["n_mc"]
    budgets, comparisons, components = [], [], []
    for source in C["configs"]:
        old_cfg = yaml.safe_load((P1 / source).read_text())
        base = P1 / old_cfg["out"]
        year = 2025 if "cert25" in source else 2026
        old_budgets = {(int(r["mag_k"]), r["budget"]): r for r in read_csv(base / "budgets.csv")}
        old_cmp = {int(r["mag_k"]): r for r in read_csv(base / "comparison.csv")}
        comps = {}
        for r in read_csv(base / "components.csv"):
            key = (int(r["mag_k"]), r["budget"])
            comps.setdefault(key, {})[r["component"]] = dict(u=float(r["u_rel_pct"]),
                nu=float(r["nu"]), dist=r["dist"], source=r["source"])
        for (mk, budget), cc in comps.items():
            for bounds in ("original", "observed_range_outward"):
                cs = {name: dict(c) for name, c in cc.items()}
                if bounds == "observed_range_outward":
                    if "ctf" in cs:
                        cs["ctf"]["u"] = C["ctf_halfwidth_pct"] / np.sqrt(3)
                    if "vendor" in cs and year == 2025:
                        cs["vendor"]["u"] = C["vendor_halfwidth_pct"] / np.sqrt(3)
                K = float(old_budgets[(mk, budget)]["K"])
                g = gum(cs)
                if bounds == "original" and not np.isclose(g["u_pct"], float(old_budgets[(mk, budget)]["u_rel_pct"]), rtol=1e-12):
                    raise AssertionError("GUM components do not reproduce historical standard uncertainty")
                for family in ("normal", "student"):
                    error = np.zeros(n)
                    for name, c in cs.items():
                        error += (1 if name == "d_ref" else -1) * draw(c, n, rng, family)
                    q = quantiles(error)
                    row = dict(year=year, mag_k=mk, budget=budget, bounds=bounds, mc_family=family,
                               K=K, **g, gum_lo=K * (1 - g["U_pct"] / 100), gum_hi=K * (1 + g["U_pct"] / 100),
                               mc_log_lo_pct=q["lo"], mc_log_hi_pct=q["hi"],
                               mc_K_lo=K * np.exp(q["lo"] / 100), mc_K_hi=K * np.exp(q["hi"] / 100),
                               mc_endpoint_half_sample_diff_pct=q["half_sample_endpoint_difference"],
                               mc_log_sd_pct=float(error.std()) if family == "normal" else np.nan,
                               status="conditional assumptions; not validated absolute coverage")
                    budgets.append(row)
                for name, c in cs.items():
                    components.append(dict(year=year, mag_k=mk, budget=budget, bounds=bounds,
                                           component=name, gum_standard_u_pct=c["u"], nu=c["nu"],
                                           mc_student_scale_pct=c["u"] if c["dist"] == "t" else np.nan,
                                           source=c["source"]))
        for mk, old in old_cmp.items():
            a, b = comps[(mk, "auto")], comps[(mk, "cert_full")]
            ua, ub = a["rep_auto"]["u"], b["rep_cert"]["u"]
            delta = float(old["diff_lnK_pct"])
            for ctf_width in C["differential_ctf_halfwidth_pct"]:
                multipliers = C["differential_vendor_multipliers"] if year == 2025 else [0]
                for multiplier in multipliers:
                    vendor_width = multiplier * C["vendor_halfwidth_pct"]
                    extras = {"est": a["est"], "sel": a["sel"],
                              "ctf_protocol": dict(u=ctf_width/np.sqrt(3), nu=np.inf, dist="rect"),
                              "vendor_difference": dict(u=vendor_width/np.sqrt(3), nu=np.inf, dist="rect")}
                    independent = dict(rep_auto=a["rep_auto"], rep_cert=b["rep_cert"], **extras)
                    g = gum(independent)
                    comparisons.append(dict(year=year, mag_k=mk, method="gum_independent_t_factor", rho=0,
                        ctf_differential_halfwidth_pct=ctf_width, vendor_differential_halfwidth_pct=vendor_width,
                        diff_log_pct=delta, lo_pct=delta-g["U_pct"], hi_pct=delta+g["U_pct"],
                        includes_zero=bool(abs(delta) <= g["U_pct"]), score=delta/g["U_pct"],
                        effective_df=g["effective_df"], coverage_factor=g["coverage_factor"],
                        std_pct=g["u_pct"], original_fixed_k2_score=float(old["En_full"])))
                    for family in ("normal", "student"):
                        for rho in C["repeatability_rho"] if family == "normal" else [0]:
                            err = ratio_errors(ua, ub, rho, extras, n, rng, family, a["rep_auto"]["nu"])
                            q = quantiles(err)
                            var = ua**2 + ub**2 - 2*rho*ua*ub + sum(c["u"]**2 for c in extras.values())
                            comparisons.append(dict(year=year, mag_k=mk, method=f"{family}_log_mc", rho=rho,
                                ctf_differential_halfwidth_pct=ctf_width, vendor_differential_halfwidth_pct=vendor_width,
                                diff_log_pct=delta, lo_pct=delta+q["lo"], hi_pct=delta+q["hi"],
                                includes_zero=bool(delta+q["lo"] <= 0 <= delta+q["hi"]),
                                std_pct=np.sqrt(var) if family == "normal" else np.nan,
                                mc_std_pct=float(err.std()) if family == "normal" else np.nan,
                                mc_endpoint_half_sample_diff_pct=q["half_sample_endpoint_difference"],
                                original_fixed_k2_score=float(old["En_full"])))
    out = P1 / cfg["out"] / "budget"
    write_csv(out / "budgets.csv", budgets)
    write_csv(out / "comparison_sensitivity.csv", comparisons)
    write_csv(out / "components.csv", components)
    write_meta(out, CFG_PATH, cfg["seed"], dict(runtime_s=round(time.time()-started, 2),
        model="GUM plus separate normal/Student log-error sensitivities; median-centred positive K",
        student="scale is s/sqrt(n); no moments reported; n=3 implies undefined variance",
        normal="plug-in standard deviations treated as known in MC; not finite-sample coverage validation",
        covariance="normal repeatability rho varied; common imaging response replaced by explicit differential scenarios",
        limitations="CTF/vendor/selection ranges conditional; 2026 CTF unvalidated; no new physical bounds established"))
    print(f"wrote {len(budgets)} budgets and {len(comparisons)} comparisons", flush=True)


if __name__ == "__main__":
    main()
