# -*- coding: utf-8 -*-
"""MOVER 多重插补：使用 2026-11-27 冻结的 audit_in 数据重跑。

替代旧 output/p0_mover_rebuilt.csv 与 p2_mover_mi.csv（507 事件）口径。
输出 MI_frozen_replication.json / .csv。
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

P = r"F:/INSPIRE_work/_float_diag/stage1/audit_in/p0_mover_rebuilt.csv"
OUT = r"F:/PNI_AKI论文/JN_submission/重传_2026-11-20/补充分析_校准DCA外部评估_2026-12-18"
SD = 6.445246
M = 20
SEED = 20261023
COV = ["asa_n", "sex_m", "or_min_n", "cr_pre"]


def fit_or(dd):
    X = sm.add_constant(dd[COV + ["pni_pre"]].astype(float), has_constant="add")
    r = sm.Logit(dd.aki_unified.astype(int), X).fit(disp=0, maxiter=200, cov_type="HC0")
    b = float(r.params["pni_pre"] * -SD)
    se = float(r.bse["pni_pre"] * SD)
    return dict(n=len(dd), events=int(dd.aki_unified.sum()), logodds=b, se=se)


def main():
    d = pd.read_csv(P, low_memory=False)
    d["asa_n"] = pd.to_numeric(d.ASA_RATING_C, errors="coerce")
    d["sex_m"] = (d.SEX.astype(str).str.upper().str.startswith("M")).astype(float)
    d["or_min_n"] = pd.to_numeric(d.or_min, errors="coerce")
    d["cr_pre"] = pd.to_numeric(d.cr_base, errors="coerce")
    d = d.rename(columns={"pni_onodera": "pni_pre"})
    pool = d[d.st_unified.notna() & d.cr_pre.notna() & d.eskd.eq(0)].copy()
    IMP_PRED = COV + ["aki_unified", "sev_unified"]
    elig = pool.dropna(subset=COV + ["aki_unified", "sev_unified"]).copy()

    cca = fit_or(elig[elig.pni_pre.notna()])
    obs = elig[elig.pni_pre.notna()].dropna(subset=IMP_PRED)
    mis_idx = elig.index[elig.pni_pre.isna()]
    Xo = sm.add_constant(obs[IMP_PRED].astype(float), has_constant="add")
    fit = sm.OLS(obs.pni_pre.astype(float), Xo).fit()
    resid = fit.resid
    Xm = elig.loc[mis_idx, IMP_PRED].astype(float)
    n_fill = int(Xm.isna().any(axis=1).sum())
    med = Xo.median()
    Xm = Xm.fillna(med)
    rng = np.random.default_rng(SEED)
    pred = fit.predict(sm.add_constant(Xm, has_constant="add").astype(float))
    ests = []
    for _ in range(M):
        imp = elig.copy()
        imp.loc[mis_idx, "pni_pre"] = pred + rng.choice(resid, size=len(pred), replace=True)
        ests.append(fit_or(imp))
    q = np.array([e["logodds"] for e in ests])
    u = np.array([e["se"] ** 2 for e in ests])
    qbar, ubar = q.mean(), u.mean()
    between = ((q - qbar) ** 2).sum() / (M - 1)
    total = ubar + (1 + 1 / M) * between
    fmi = ((1 + 1 / M) * between) / total

    res = {
        "meta": {"data": P, "seed": SEED, "m": M, "SD_PNI": SD,
                 "method": "stochastic regression imputation; residual resampling; parameter uncertainty not propagated",
                 "n_fill_predictors": n_fill},
        "pool": {"n": len(pool), "events": int(pool.aki_unified.sum()),
                 "measured_pni": int(pool.pni_pre.notna().sum()),
                 "missing_pni": int(pool.pni_pre.isna().sum())},
        "analytic": {"n": len(elig), "events": int(elig.aki_unified.sum()),
                     "measured_pni": int(elig.pni_pre.notna().sum()),
                     "missing_pni": int(elig.pni_pre.isna().sum())},
        "imputation_model": {"r2": float(fit.rsquared), "resid_sd": float(resid.std())},
        "CCA": {"n": cca["n"], "events": cca["events"],
                "OR": float(np.exp(cca["logodds"])),
                "lo": float(np.exp(cca["logodds"] - 1.96 * cca["se"])),
                "hi": float(np.exp(cca["logodds"] + 1.96 * cca["se"]))},
        "MI": {"n": ests[0]["n"], "events": ests[0]["events"],
               "OR": float(np.exp(qbar)),
               "lo": float(np.exp(qbar - 1.96 * np.sqrt(total))),
               "hi": float(np.exp(qbar + 1.96 * np.sqrt(total))),
               "FMI": float(fmi)},
    }
    with open(os.path.join(OUT, "MI_frozen_replication.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
    pd.DataFrame([{"analysis": "CCA", **res["CCA"]},
                  {"analysis": "MI", **res["MI"]}]).to_csv(
        os.path.join(OUT, "MI_frozen_replication.csv"), index=False)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
