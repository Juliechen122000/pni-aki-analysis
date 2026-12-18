# -*- coding: utf-8 -*-
"""补充分析：校准、决策曲线头对头、replication 外部评估（2026-12-18）。

只读冻结分析数据，输出：
  1) derivation 队列校准（表观、bootstrap 乐观校正、OOB）
  2) derivation 队列 DCA 全阈值曲线与头对头净获益差
  3) replication 队列固定系数外部评估（AUC、校准、ΔAUC）
  4) 图与表，供写入补充材料

数据：
  F:/INSPIRE_work/_float_diag/stage1/audit_in/p0_aki_inspire_harmonized.csv
  F:/INSPIRE_work/_float_diag/stage1/audit_in/p0_mover_rebuilt.csv
"""
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit, logit

DATA_I = r"F:/INSPIRE_work/_float_diag/stage1/audit_in/p0_aki_inspire_harmonized.csv"
DATA_M = r"F:/INSPIRE_work/_float_diag/stage1/audit_in/p0_mover_rebuilt.csv"
OUT = r"F:/PNI_AKI论文/JN_submission/重传_2026-11-20/补充分析_校准DCA外部评估_2026-12-18"
FIG = os.path.join(OUT, "figures")
SD_PNI = 6.445246
SEED = 20261024
B = 500
THR = np.round(np.arange(0.05, 0.3001, 0.01), 4)

COV_A = ["asa_n", "sex_m", "op_duration", "cr_pre"]
COV_B = ["age", "male", "asa_n", "op_duration", "cr_pre", "open_", "emop_"]
MODELS_B = {
    "M0": COV_B,
    "M1_PNI": COV_B + ["pni_sd"],
    "M2_alb": COV_B + ["alb"],
    "M4_alb_ALC": COV_B + ["alb", "alc_sd"],
}
MODELS_A = {
    "A0": COV_A,
    "A1_PNI": COV_A + ["pni_sd"],
    "A2_alb": COV_A + ["alb"],
    "A4_alb_ALC": COV_A + ["alb", "alc_sd"],
}

os.makedirs(FIG, exist_ok=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def auc(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def nb(y, p, pt):
    y = np.asarray(y)
    p = np.asarray(p)
    tp = ((p >= pt) & (y == 1)).sum() / len(y)
    fp = ((p >= pt) & (y == 0)).sum() / len(y)
    return float(tp - fp * pt / (1 - pt))


def fit_logit(D, y, cols, idx=None):
    X = sm.add_constant(D[cols].astype(float), has_constant="add")
    yy = y
    if idx is not None:
        X = X.iloc[idx]
        yy = y[idx]
    m = sm.Logit(yy, X).fit(disp=0, maxiter=200)
    return m


def pred_in(D, cols, res):
    X = sm.add_constant(D[cols].astype(float), has_constant="add")
    return expit(X.values @ np.asarray(res.params))


def cal_stats(y, p):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    lp = logit(p)
    off = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(),
                 offset=lp).fit(disp=0)
    citl = float(np.asarray(off.params)[0])
    cal = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit(disp=0)
    slope = float(np.asarray(cal.params)[1])
    return {
        "slope": slope, "CITL": citl,
        "Brier": float(np.mean((y - p) ** 2)),
        "obs_prev": float(y.mean()), "mean_pred": float(p.mean()),
    }


def summ(x, est=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return {"n": int(len(x)), "est": float(est) if est is not None else None}
    lo, hi = np.percentile(x, 2.5), np.percentile(x, 97.5)
    return {
        "n": int(len(x)),
        "est": float(est) if est is not None else float(np.nanmean(x)),
        "boot_mean": float(np.nanmean(x)),
        "boot_sd": float(np.nanstd(x, ddof=1)),
        "lo95": float(lo), "hi95": float(hi),
        "bootstrap_tail_proportion_not_P": float(min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean()))),
    }


def cal_curve(y, p, nbin=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), nbin, labels=False)
    df = pd.DataFrame({"p": p, "y": np.asarray(y), "bin": q})
    g = df.groupby("bin").agg(n=("y", "size"), events=("y", "sum"),
                              mean_pred=("p", "mean"), observed=("y", "mean"))
    g["expected"] = g["mean_pred"] * g["n"]
    return g.reset_index()


def prep_inspire():
    d = pd.read_csv(DATA_I, low_memory=False)
    d = d[(d.eskd == 0) & (d.ltx == 0) & (d.elig == True)].copy()
    d["male"] = (d.sex.astype(str) == "M").astype(int)
    d["sex_m"] = d["male"]
    d["asa_n"] = pd.to_numeric(d.asa, errors="coerce")
    d["op_duration"] = pd.to_numeric(d.opend_time, errors="coerce") - pd.to_numeric(d.opstart_time, errors="coerce")
    d["cr_pre"] = pd.to_numeric(d.cr, errors="coerce")
    d["open_"] = (d.pcs.astype(str).str[4] == "0").astype(int)
    d["emop_"] = (pd.to_numeric(d.emop, errors="coerce") == 1).astype(int)
    d["alc"] = pd.to_numeric(d.wbc, errors="coerce") * pd.to_numeric(d.lym, errors="coerce") / 100.0
    d["pni_sd"] = pd.to_numeric(d.pni_onodera, errors="coerce") / SD_PNI
    d["alb"] = pd.to_numeric(d.alb, errors="coerce")
    alc_mean = d["alc"].mean()
    alc_sd = d["alc"].std()
    d["alc_sd"] = (d["alc"] - alc_mean) / alc_sd
    need = sorted(set(sum(MODELS_B.values(), [])) | {"aki_unified"})
    D = d.dropna(subset=need).copy()
    return D, D["aki_unified"].astype(int).values, alc_mean, alc_sd


def prep_mover(alc_mean, alc_sd):
    d = pd.read_csv(DATA_M, low_memory=False)
    d = d[d.st_unified.notna() & d.cr_base.notna() & d.eskd.eq(0) & d.pni_onodera.notna()].copy()
    d["sex_m"] = (d.SEX.astype(str).str.upper().str.startswith("M")).astype(int)
    d["asa_n"] = pd.to_numeric(d.ASA_RATING_C, errors="coerce")
    d["op_duration"] = pd.to_numeric(d.or_min, errors="coerce")
    d["cr_pre"] = pd.to_numeric(d.cr_base, errors="coerce")
    d["pni_sd"] = pd.to_numeric(d.pni_onodera, errors="coerce") / SD_PNI
    d["alb"] = pd.to_numeric(d.alb, errors="coerce")
    d["alc"] = pd.to_numeric(d.alc, errors="coerce")
    d["alc_sd"] = (d["alc"] - alc_mean) / alc_sd
    need = sorted(set(sum(MODELS_A.values(), [])) | {"aki_unified"})
    D = d.dropna(subset=need).copy()
    return D, D["aki_unified"].astype(int).values


def plot_cal(der_curve, ext_curve, path_pdf, path_png):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, curves, title in [
        (axes[0], der_curve, "Derivation (bootstrap OOB)"),
        (axes[1], ext_curve, "Replication (fixed coefficients)"),
    ]:
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
        for label, g in curves.items():
            ax.plot(g["mean_pred"], g["observed"], "o-", ms=4, label=label)
        ax.set_xlim(0, min(1, max(g["mean_pred"].max() for g in curves.values()) * 1.1))
        ax.set_ylim(0, min(1, max(g["observed"].max() for g in curves.values()) * 1.15))
        ax.set_xlabel("Predicted risk")
        ax.set_ylabel("Observed risk")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path_pdf)
    fig.savefig(path_png, dpi=200)
    plt.close(fig)


def plot_dca(curve, path_pdf, path_png):
    fig, ax = plt.subplots(figsize=(7.2, 5))
    colors = {"M0": "0.35", "M1_PNI": "#d62728", "M2_alb": "#1f77b4",
              "M4_alb_ALC": "#2ca02c", "Treat all": "#ff7f0e", "Treat none": "0.6"}
    for k in ["M0", "M1_PNI", "M2_alb", "M4_alb_ALC", "Treat all", "Treat none"]:
        ax.plot(curve["threshold"], curve[k], label=k, color=colors[k],
                lw=2 if k != "M0" else 1.5)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve analysis (derivation cohort)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path_pdf)
    fig.savefig(path_png, dpi=200)
    plt.close(fig)


def main():
    DI, yi, alc_mean, alc_sd = prep_inspire()
    DM, ym = prep_mover(alc_mean, alc_sd)
    print(f"Derivation n={len(DI)} events={int(yi.sum())}", flush=True)
    print(f"Replication n={len(DM)} events={int(ym.sum())}", flush=True)

    # ---------- Derivation: full fits ----------
    fits = {k: fit_logit(DI, yi, v) for k, v in MODELS_B.items()}
    P = {k: pred_in(DI, MODELS_B[k], fits[k]) for k in MODELS_B}
    cal_app = {k: cal_stats(yi, P[k]) for k in P}
    auc_pt = {k: auc(yi, P[k]) for k in P}

    ev_idx = np.where(yi == 1)[0]
    ne_idx = np.where(yi == 0)[0]
    rng = np.random.default_rng(SEED)
    opt = {k: {m: [] for m in ["slope", "CITL", "Brier"]} for k in MODELS_B}
    dnb = {k: [] for k in ["M1_minus_M2", "M4_minus_M2", "M1_minus_M0", "M2_minus_M0", "M4_minus_M0"]}
    oob_sum = {k: np.zeros(len(DI)) for k in MODELS_B}
    oob_cnt = np.zeros(len(DI))

    for b in range(B):
        idx = np.concatenate([rng.choice(ev_idx, len(ev_idx), replace=True),
                              rng.choice(ne_idx, len(ne_idx), replace=True)])
        fb = {k: fit_logit(DI, yi, v, idx) for k, v in MODELS_B.items()}
        pb = {k: pred_in(DI.iloc[idx], MODELS_B[k], fb[k]) for k in MODELS_B}
        for k in MODELS_B:
            s_boot = cal_stats(yi[idx], pb[k])
            p_full = pred_in(DI, MODELS_B[k], fb[k])
            s_full = cal_stats(yi, p_full)
            for m in opt[k]:
                opt[k][m].append(s_boot[m] - s_full[m])
            mask = np.ones(len(DI), dtype=bool)
            mask[idx] = False
            oob_sum[k][mask] += pred_in(DI.iloc[mask], MODELS_B[k], fb[k])
        oob_cnt[mask] += 1

        yb = yi[idx]
        for t in THR:
            nbv = {k: nb(yb, pb[k], t) for k in MODELS_B}
            dnb["M1_minus_M2"].append(nbv["M1_PNI"] - nbv["M2_alb"])
            dnb["M4_minus_M2"].append(nbv["M4_alb_ALC"] - nbv["M2_alb"])
            dnb["M1_minus_M0"].append(nbv["M1_PNI"] - nbv["M0"])
            dnb["M2_minus_M0"].append(nbv["M2_alb"] - nbv["M0"])
            dnb["M4_minus_M0"].append(nbv["M4_alb_ALC"] - nbv["M0"])
        if (b + 1) % 100 == 0:
            print(f"  derivation bootstrap {b+1}/{B}", flush=True)

    cal_corrected = {}
    for k in MODELS_B:
        cal_corrected[k] = {
            m: {"apparent": cal_app[k][m],
                "optimism": float(np.mean(opt[k][m])),
                "corrected": cal_app[k][m] - float(np.mean(opt[k][m]))}
            for m in ["slope", "CITL", "Brier"]
        }

    oob_p = {k: oob_sum[k] / np.maximum(oob_cnt, 1) for k in MODELS_B}
    covered = oob_cnt > 0
    cal_oob = {k: cal_stats(yi[covered], oob_p[k][covered]) for k in MODELS_B}
    der_curves = {k: cal_curve(yi[covered], oob_p[k][covered]) for k in ["M2_alb", "M4_alb_ALC"]}

    # ---------- DCA curve and head-to-head ----------
    curve_rows = []
    for t in THR:
        row = {"threshold": float(t)}
        for k in MODELS_B:
            row[k] = nb(yi, P[k], t)
        row["Treat all"] = nb(yi, np.ones(len(yi)), t)
        row["Treat none"] = 0.0
        curve_rows.append(row)
    curve = pd.DataFrame(curve_rows)
    curve.to_csv(os.path.join(OUT, "dca_curve_data.csv"), index=False)

    head_rows = []
    for name, a, bb in [("M1_minus_M2", "M1_PNI", "M2_alb"),
                        ("M4_minus_M2", "M4_alb_ALC", "M2_alb"),
                        ("M1_minus_M0", "M1_PNI", "M0"),
                        ("M2_minus_M0", "M2_alb", "M0"),
                        ("M4_minus_M0", "M4_alb_ALC", "M0")]:
        arr = np.asarray(dnb[name]).reshape(B, len(THR))
        for j, t in enumerate(THR):
            est = nb(yi, P[a], t) - nb(yi, P[bb], t)
            s = summ(arr[:, j], est)
            head_rows.append({"contrast": name, "threshold": float(t), **s})
    head = pd.DataFrame(head_rows)
    head.to_csv(os.path.join(OUT, "dca_head_to_head.csv"), index=False)

    # ---------- Replication: fixed-coefficient external evaluation ----------
    fits_A = {k: fit_logit(DI, yi, v) for k, v in MODELS_A.items()}
    PE = {k: pred_in(DM, MODELS_A[k], fits_A[k]) for k in MODELS_A}
    ext_auc = {k: auc(ym, PE[k]) for k in PE}
    ext_cal = {k: cal_stats(ym, PE[k]) for k in PE}
    ext_curves = {k: cal_curve(ym, PE[k]) for k in ["A2_alb", "A4_alb_ALC"]}

    rng_m = np.random.default_rng(SEED)
    evm = np.where(ym == 1)[0]
    nem = np.where(ym == 0)[0]
    boot_ext = {"A1_minus_A0": [], "A4_minus_A2": []}
    for b in range(B):
        idx = np.concatenate([rng_m.choice(evm, len(evm), replace=True),
                              rng_m.choice(nem, len(nem), replace=True)])
        yb = ym[idx]
        boot_ext["A1_minus_A0"].append(auc(yb, PE["A1_PNI"][idx]) - auc(yb, PE["A0"][idx]))
        boot_ext["A4_minus_A2"].append(auc(yb, PE["A4_alb_ALC"][idx]) - auc(yb, PE["A2_alb"][idx]))
    ext_boot = {
        "A1_minus_A0": summ(boot_ext["A1_minus_A0"], ext_auc["A1_PNI"] - ext_auc["A0"]),
        "A4_minus_A2": summ(boot_ext["A4_minus_A2"], ext_auc["A4_alb_ALC"] - ext_auc["A2_alb"]),
    }

    # ---------- 输出 ----------
    der_curves_df = pd.concat([g.assign(model=k) for k, g in der_curves.items()], ignore_index=True)
    der_curves_df.to_csv(os.path.join(OUT, "calibration_oob_derivation.csv"), index=False)
    ext_curves_df = pd.concat([g.assign(model=k) for k, g in ext_curves.items()], ignore_index=True)
    ext_curves_df.to_csv(os.path.join(OUT, "calibration_external_replication.csv"), index=False)

    with open(os.path.join(OUT, "MI_frozen_replication.json"), encoding="utf-8") as f:
        mi_dict = json.load(f)

    result = {
        "meta": {
            "data_I": DATA_I, "md5_I": md5(DATA_I),
            "data_M": DATA_M, "md5_M": md5(DATA_M),
            "seed": SEED, "bootstrap": B,
            "SD_PNI": SD_PNI,
            "thresholds": [float(t) for t in THR],
            "note": "Calibration/DCA/replication supplement; exploratory, not a prespecified prediction-model study.",
        },
        "derivation": {
            "n": len(DI), "events": int(yi.sum()),
            "auc": auc_pt,
            "calibration_apparent": cal_app,
            "calibration_optimism_corrected": cal_corrected,
            "calibration_oob": cal_oob,
            "oob_covered_n": int(covered.sum()),
        },
        "dca": {
            "point_by_threshold": curve.to_dict(orient="records"),
            "head_to_head": head_rows,
        },
        "replication_external": {
            "n": len(DM), "events": int(ym.sum()),
            "auc": ext_auc,
            "calibration": ext_cal,
            "bootstrap_dauc": ext_boot,
            "multiple_imputation_frozen": mi_dict,
        },
    }
    with open(os.path.join(OUT, "补充分析结果.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)

    plot_cal(der_curves, ext_curves,
             os.path.join(FIG, "SupplementaryFigureS3_calibration.pdf"),
             os.path.join(FIG, "SupplementaryFigureS3_calibration.png"))
    plot_dca(curve,
             os.path.join(FIG, "SupplementaryFigureS4_dca.pdf"),
             os.path.join(FIG, "SupplementaryFigureS4_dca.png"))

    print("===== SUMMARY =====", flush=True)
    print(json.dumps({
        "derivation_auc": auc_pt,
        "calibration_oob": {k: {m: round(v[m], 4) for m in ["slope", "CITL", "Brier"]}
                            for k, v in cal_oob.items()},
        "dca_head_10_20": [r for r in head_rows if float(r["threshold"]) in (0.1, 0.2)],
        "replication_auc": ext_auc,
        "replication_calibration": {k: {m: round(v[m], 4) for m in ["slope", "CITL", "Brier"]}
                                    for k, v in ext_cal.items()},
        "replication_bootstrap": ext_boot,
    }, ensure_ascii=False, indent=2), flush=True)
    print("[OK]", OUT, flush=True)


if __name__ == "__main__":
    main()
