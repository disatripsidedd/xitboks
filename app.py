import argparse
import io
import json
import pickle
import socket
import sys
import threading
import time
import warnings
import webbrowser
import xml.etree.ElementTree as ET
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.preprocessing import OneHotEncoder, PowerTransformer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import main as m

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

HTML_PATH = SCRIPT_DIR / "hitbox.html"
CACHE_PATH = SCRIPT_DIR / "outputs" / "hitbox_ensemble_v7.pkl"
CACHE_VERSION = "v7_hybrid_pruned_probit_full4"

PROBIT_NUM_IDX = [m.FULL_EM_NUM_COLS.index(c) for c in m.PROBIT_NUM_COLS]
POS_SKEWED_IDX = {m.FULL_EM_NUM_COLS.index(c) for c in m.POS_SKEWED_COLS}
PRICE_IDX_FULL = m.FULL_EM_NUM_COLS.index(m.PRICE_COL)
PRICE_IDX_P = m.PROBIT_NUM_COLS.index(m.PRICE_COL)
WISH_IDX_P = m.PROBIT_NUM_COLS.index(m.WISH_COL)
VIEWS_IDX_P = m.PROBIT_NUM_COLS.index("Просмотры трейлера (тыс.)")


def _to_probit(p: np.ndarray | float) -> np.ndarray | float:
    return norm.ppf(np.clip(p, 1e-6, 1.0 - 1e-6))


def _fit_marginal_probit_params(
    Z_aug: np.ndarray, y: np.ndarray, pats: list, D_em: int, l2: float = 15.0
) -> tuple[np.ndarray, float]:
    N, D = Z_aug.shape
    y_f = y.astype(np.float64)

    def loss_and_grad(params: np.ndarray):
        w = params[:D]
        b = params[D]
        w_em = w[:D_em]

        z_mean = Z_aug @ w + b
        denom = np.ones(N, dtype=np.float64)
        for idxs, mis, S_c in pats:
            if S_c is not None:
                wm = w_em[mis]
                denom[idxs] = np.sqrt(1.0 + max(0.0, float(wm @ S_c @ wm)))

        eta = z_mean / denom
        p = np.clip(norm.cdf(eta), 1e-12, 1.0 - 1e-12)
        phi = norm.pdf(eta)

        ll = -np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p))
        loss = ll + 0.5 * (l2 / N) * float(np.sum(w ** 2))

        g = (p - y_f) / (p * (1.0 - p)) * phi
        grad_b = float(np.mean(g / denom))
        grad_w = (Z_aug.T @ (g / denom)) / N + (l2 / N) * w

        for idxs, mis, S_c in pats:
            if S_c is not None:
                coeff = float(np.sum((g[idxs] * z_mean[idxs]) / (denom[idxs] ** 3))) / N
                grad_w[:D_em][mis] -= coeff * (S_c @ w_em[mis])

        grad = np.empty(D + 1, dtype=np.float64)
        grad[:D] = grad_w
        grad[D] = grad_b
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(D + 1), jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return res.x[:D].copy(), float(res.x[D])


def _predict_mp_batch(Z_aug: np.ndarray, pats: list, D_em: int, w: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray]:
    zm = Z_aug @ w + b
    den = np.ones(len(Z_aug), dtype=np.float64)
    w_em = w[:D_em]
    for idxs, mis, S_c in pats:
        if S_c is not None:
            wm = w_em[mis]
            den[idxs] = np.sqrt(1.0 + max(0.0, float(wm @ S_c @ wm)))
    return norm.cdf(zm / den), den


def train_full_ensemble(data_dir: Path | None = None, seed: int = 42) -> dict:
    t0 = time.time()
    resolved_dir = m.resolve_data_dir(data_dir)
    train_raw = pd.read_csv(resolved_dir / "train.csv")
    y = train_raw[m.TARGET_COL].values
    X_raw = m.clean_raw(train_raw)
    X_log = m.apply_pure_log(X_raw)

    has_b = X_raw[m.BUDGET_COL].notna().astype(np.float64).values
    ind = X_raw["Инди-игра"].values.astype(np.float64)
    w_na = X_raw[m.WISH_COL].isna().astype(np.float64).values

    hb_m, hb_s = float(has_b.mean()), float(has_b.std() + 1e-6)
    hb_s_arr = (has_b - hb_m) / hb_s
    hbi_r = has_b * (1.0 - ind)
    hbi_m, hbi_s = float(hbi_r.mean()), float(hbi_r.std() + 1e-6)
    hbi_s_arr = (hbi_r - hbi_m) / hbi_s

    g_na = X_log["Жанр"].isna().values
    ohe_g = OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False)
    ohe_g.fit(X_log.loc[~g_na, ["Жанр"]])
    fallback_g = str(X_log.loc[~g_na, "Жанр"].iloc[0])
    cg = ohe_g.transform(X_log[["Жанр"]].fillna(fallback_g))
    cg[g_na] = np.nan

    ohe_e = OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False)
    ce = ohe_e.fit_transform(X_log[["Игровой движок"]].fillna("Missing"))
    c_all = np.hstack([cg, ce])

    raw_p = np.hstack([X_log[m.PROBIT_NUM_COLS].values, cg])
    m_p = np.nanmean(raw_p, axis=0)
    s_p = np.nanstd(raw_p, axis=0)
    s_p[s_p < 1e-6] = 1.0
    Z_p = (raw_p - m_p) / s_p

    mu_p, Sig_p = m.fit_gaussian_em(Z_p, n_iter=25, reg=2e-3)
    Z_hat_p, pats_p = m.conditional_moments(Z_p, mu_p, Sig_p)
    D_em_p = Z_p.shape[1]

    p_usd = np.clip(np.expm1(Z_hat_p[:, PRICE_IDX_P] * s_p[PRICE_IDX_P] + m_p[PRICE_IDX_P]), 0.0, 200.0)
    pl_m, pl_s = float(p_usd.mean()), float(p_usd.std() + 1e-6)
    pl_s_arr = (p_usd - pl_m) / pl_s

    Z_aug1 = np.hstack([Z_hat_p, hbi_s_arr[:, None], pl_s_arr[:, None]])
    w1, b1 = _fit_marginal_probit_params(Z_aug1, y, pats_p, D_em_p, l2=15.0)
    p1_tr, _ = _predict_mp_batch(Z_aug1, pats_p, D_em_p, w1, b1)

    pt = PowerTransformer(method="yeo-johnson")
    pt_num = pt.fit_transform(X_raw[m.PROBIT_NUM_COLS].values)
    raw_pt = np.hstack([pt_num, cg])
    m_pt = np.nanmean(raw_pt, axis=0)
    s_pt = np.nanstd(raw_pt, axis=0)
    s_pt[s_pt < 1e-6] = 1.0
    Z_pt = (raw_pt - m_pt) / s_pt

    mu_pt, Sig_pt = m.fit_gaussian_em(Z_pt, n_iter=25, reg=2e-3)
    Z_pt_hat, pt_pats = m.conditional_moments(Z_pt, mu_pt, Sig_pt)
    Z_aug2 = np.hstack([Z_pt_hat, hbi_s_arr[:, None], pl_s_arr[:, None]])
    w2, b2 = _fit_marginal_probit_params(Z_aug2, y, pt_pats, D_em_p, l2=15.0)
    p2_tr, _ = _predict_mp_batch(Z_aug2, pt_pats, D_em_p, w2, b2)

    raw_f = np.hstack([X_log[m.FULL_EM_NUM_COLS].values, c_all])
    m_f = np.nanmean(raw_f, axis=0)
    s_f = np.nanstd(raw_f, axis=0)
    s_f[s_f < 1e-6] = 1.0
    Z_f = (raw_f - m_f) / s_f

    mu_f, Sig_f = m.fit_gaussian_em(Z_f, n_iter=25, reg=2e-3)
    Z_hat_f, _ = m.conditional_moments(Z_f, mu_f, Sig_f)

    budget_idx_full = m.FULL_EM_NUM_COLS.index(m.BUDGET_COL)
    no_b_num_idx = [i for i in range(Z_f.shape[1]) if i != budget_idx_full]
    cb_X = np.hstack([Z_hat_f[:, no_b_num_idx], hb_s_arr[:, None], w_na[:, None]])

    cb2, it2 = m.fit_catboost_leakage_free(cb_X, y, depth=2, learning_rate=0.025, seed=seed)
    cb1, it1 = m.fit_catboost_leakage_free(cb_X, y, depth=1, learning_rate=0.03, seed=seed + 1)

    p3_tr = cb2.predict_proba(cb_X)[:, 1]
    p4_tr = cb1.predict_proba(cb_X)[:, 1]

    W = m.BLEND_WEIGHTS
    p_blend_tr = norm.cdf(
        W["MP_PureLog_Pruned_HBI"] * _to_probit(p1_tr)
        + W["MP_Power_Pruned_HBI"] * _to_probit(p2_tr)
        + W["CatBoost_d2_EM"] * _to_probit(p3_tr)
        + W["CatBoost_d1_EM"] * _to_probit(p4_tr)
    )
    train_quantiles = [float(np.quantile(p_blend_tr, q / 100.0)) for q in range(101)]

    bundle = {
        "cache_version": CACHE_VERSION,
        "genres": ohe_g.categories_[0].tolist(),
        "engines": ohe_e.categories_[0].tolist(),
        "D_em_p": int(D_em_p),
        "no_b_num_idx": no_b_num_idx,
        "hb_m": hb_m,
        "hb_s": hb_s,
        "hbi_m": hbi_m,
        "hbi_s": hbi_s,
        "pl_m": pl_m,
        "pl_s": pl_s,
        "m_p": m_p,
        "s_p": s_p,
        "mu_p": mu_p,
        "Sig_p": Sig_p,
        "w1": w1,
        "b1": b1,
        "pt": pt,
        "m_pt": m_pt,
        "s_pt": s_pt,
        "mu_pt": mu_pt,
        "Sig_pt": Sig_pt,
        "w2": w2,
        "b2": b2,
        "m_f": m_f,
        "s_f": s_f,
        "mu_f": mu_f,
        "Sig_f": Sig_f,
        "cb2": cb2,
        "cb1": cb1,
        "cb_iters": {"d2": it2, "d1": it1},
        "weights": dict(W),
        "train_quantiles": train_quantiles,
    }
    print(
        f"[OK] Trained full 4-model v7 ensemble in {time.time() - t0:.1f}s "
        f"(CatBoost iters: d2={it2}, d1={it1})",
        flush=True,
    )
    return bundle


def load_or_train_ensemble(retrain: bool = False) -> dict:
    if not retrain and CACHE_PATH.is_file():
        try:
            with open(CACHE_PATH, "rb") as f:
                bundle = pickle.load(f)
            if bundle.get("cache_version") == CACHE_VERSION:
                print(f"[OK] Loaded cached 4-model v7 ensemble from {CACHE_PATH}", flush=True)
                return bundle
        except Exception as exc:
            print(f"[WARN] Could not load cache ({exc}), retraining...", flush=True)

    bundle = train_full_ensemble()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[OK] Saved ensemble cache to {CACHE_PATH}", flush=True)
    return bundle


def _to_float_or_nan(val) -> float:
    if val is None or val == "":
        return np.nan
    try:
        v = float(val)
        return v if np.isfinite(v) and v >= 0.0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def _clean_bound(val, col_name: str) -> float:
    v = _to_float_or_nan(val)
    if not np.isfinite(v):
        return np.nan
    if col_name in m.ANOMALY_BOUNDS:
        lo, hi = m.ANOMALY_BOUNDS[col_name]
        if v < lo or v > hi:
            return np.nan
    return v


def predict_single(bundle: dict, state: dict, include_recs: bool = True) -> dict:
    year_val = min(2026.0, max(2010.0, float(state.get("year", 2026))))
    indie = 1.0 if state.get("indie") else 0.0
    multi = 1.0 if state.get("multi") else 0.0
    early_access = 1.0 if state.get("earlyAccess") else 0.0
    controller = 1.0 if state.get("controller") else 0.0
    age_val = float(state.get("age", 12))

    raw_num = np.array([
        year_val,
        indie,
        _to_float_or_nan(state.get("team")),
        _to_float_or_nan(state.get("price")),
        multi,
        early_access,
        controller,
        _to_float_or_nan(state.get("langs")),
        _to_float_or_nan(state.get("sizeGb")),
        _to_float_or_nan(state.get("wishlistsK")),
        _to_float_or_nan(state.get("viewsK")),
        age_val,
        _to_float_or_nan(state.get("budgetK")),
    ], dtype=np.float64)

    log_num = raw_num.copy()
    for idx in POS_SKEWED_IDX:
        if np.isfinite(log_num[idx]):
            log_num[idx] = np.log(max(1e-6, log_num[idx]))
    if np.isfinite(log_num[PRICE_IDX_FULL]):
        log_num[PRICE_IDX_FULL] = np.log1p(max(0.0, log_num[PRICE_IDX_FULL]))

    raw_num_p = raw_num[PROBIT_NUM_IDX]
    log_num_p = log_num[PROBIT_NUM_IDX]

    genres = bundle["genres"]
    engines = bundle["engines"]
    genre_val = state.get("genre") or None
    engine_val = state.get("engine") or "Unity"

    if genre_val and genre_val in genres:
        cg = np.array([1.0 if g == genre_val else 0.0 for g in genres], dtype=np.float64)
    else:
        cg = np.full(len(genres), np.nan, dtype=np.float64)
    ce = np.array([1.0 if e == engine_val else 0.0 for e in engines], dtype=np.float64)
    c_row = np.concatenate([cg, ce])

    has_b = 1.0 if np.isfinite(raw_num[12]) else 0.0
    hb_s = (has_b - bundle["hb_m"]) / bundle["hb_s"]
    hbi_s = (has_b * (1.0 - indie) - bundle["hbi_m"]) / bundle["hbi_s"]
    wish_na = 0.0 if np.isfinite(raw_num[9]) else 1.0

    D_em_p = bundle["D_em_p"]

    raw_p = np.concatenate([log_num_p, cg])[None, :]
    Z_p = (raw_p - bundle["m_p"]) / bundle["s_p"]
    Z_hat1, pats1 = m.conditional_moments(Z_p, bundle["mu_p"], bundle["Sig_p"])
    p_usd = float(np.clip(np.expm1(Z_hat1[0, PRICE_IDX_P] * bundle["s_p"][PRICE_IDX_P] + bundle["m_p"][PRICE_IDX_P]), 0.0, 200.0))
    pl_s = (p_usd - bundle["pl_m"]) / bundle["pl_s"]

    Z_aug1 = np.hstack([Z_hat1, np.array([[hbi_s, pl_s]])])
    p1_arr, den1_arr = _predict_mp_batch(Z_aug1, pats1, D_em_p, bundle["w1"], bundle["b1"])
    p1 = float(p1_arr[0])
    denom = float(den1_arr[0])

    pt_num = bundle["pt"].transform(raw_num_p[None, :])[0]
    raw_pt = np.concatenate([pt_num, cg])[None, :]
    Z_pt = (raw_pt - bundle["m_pt"]) / bundle["s_pt"]
    Z_hat2, pats2 = m.conditional_moments(Z_pt, bundle["mu_pt"], bundle["Sig_pt"])
    Z_aug2 = np.hstack([Z_hat2, np.array([[hbi_s, pl_s]])])
    p2_arr, _ = _predict_mp_batch(Z_aug2, pats2, D_em_p, bundle["w2"], bundle["b2"])
    p2 = float(p2_arr[0])

    raw_f = np.concatenate([log_num, c_row])[None, :]
    Z_f = (raw_f - bundle["m_f"]) / bundle["s_f"]
    Z_hat_f, _ = m.conditional_moments(Z_f, bundle["mu_f"], bundle["Sig_f"])
    cb_row = np.hstack([Z_hat_f[:, bundle["no_b_num_idx"]], np.array([[hb_s, wish_na]])])
    p3 = float(bundle["cb2"].predict_proba(cb_row)[0, 1])
    p4 = float(bundle["cb1"].predict_proba(cb_row)[0, 1])

    W = bundle["weights"]
    prob = float(norm.cdf(
        W["MP_PureLog_Pruned_HBI"] * _to_probit(p1)
        + W["MP_Power_Pruned_HBI"] * _to_probit(p2)
        + W["CatBoost_d2_EM"] * _to_probit(p3)
        + W["CatBoost_d1_EM"] * _to_probit(p4)
    ))

    q_arr = bundle["train_quantiles"]
    percentile = min(100, max(0, int(np.searchsorted(q_arr, prob))))

    z1 = Z_hat1[0]
    wish_imp = None
    if not np.isfinite(raw_num_p[WISH_IDX_P]):
        wish_imp = float(max(0.0, np.exp(z1[WISH_IDX_P] * bundle["s_p"][WISH_IDX_P] + bundle["m_p"][WISH_IDX_P]) * 1000.0))
    views_imp = None
    if not np.isfinite(raw_num_p[VIEWS_IDX_P]):
        views_imp = float(max(0.0, np.exp(z1[VIEWS_IDX_P] * bundle["s_p"][VIEWS_IDX_P] + bundle["m_p"][VIEWS_IDX_P]) * 1000.0))

    w1 = bundle["w1"]
    b1 = bundle["b1"]
    g_off = len(raw_num_p)
    raw_contrib = [
        {"name": "Вишлисты", "eta": float((z1[WISH_IDX_P] * w1[WISH_IDX_P]) / denom)},
        {"name": "Просмотры трейлера", "eta": float((z1[VIEWS_IDX_P] * w1[VIEWS_IDX_P]) / denom)},
        {"name": "Инди-игра (вкл.)" if indie > 0.5 else "Не инди-игра", "eta": float((z1[0] * w1[0]) / denom)},
        {"name": "Цена", "eta": float((z1[PRICE_IDX_P] * w1[PRICE_IDX_P] + pl_s * w1[D_em_p + 1]) / denom)},
        {"name": "Мультиплеер (вкл.)" if multi > 0.5 else "Без мультиплеера", "eta": float((z1[3] * w1[3]) / denom)},
        {"name": "Ранний доступ (вкл.)" if early_access > 0.5 else "Полный релиз 1.0", "eta": float((z1[4] * w1[4]) / denom)},
        {"name": "Контроллеры (вкл.)" if controller > 0.5 else "Без контроллеров", "eta": float((z1[5] * w1[5]) / denom)},
        {"name": "Размер игры", "eta": float((z1[7] * w1[7]) / denom)},
        {"name": "Размер команды", "eta": float((z1[1] * w1[1]) / denom)},
        {"name": "Языки", "eta": float((z1[6] * w1[6]) / denom)},
        {"name": f"Жанр: {genre_val}" if genre_val else "Жанр (EM)", "eta": float(np.sum(z1[g_off:D_em_p] * w1[g_off:D_em_p]) / denom)},
        {"name": "Бюджет издателя", "eta": float((hbi_s * w1[D_em_p]) / denom)},
    ]
    total_eta = sum(item["eta"] for item in raw_contrib)
    base_prob = float(norm.cdf(b1 / denom))
    total_dp = prob - base_prob
    local_slope = float(norm.pdf(b1 / denom))
    scale_to_p = (total_dp / total_eta) if abs(total_eta) > 1e-5 else local_slope
    contributions = sorted(
        [{"name": it["name"], "eta": round(it["eta"], 5), "deltaPp": round(it["eta"] * scale_to_p * 100.0, 2)} for it in raw_contrib],
        key=lambda x: abs(x["eta"]),
        reverse=True,
    )

    recommendations = []
    if include_recs:
        candidates = []
        if not state.get("controller"):
            candidates.append(("Добавить поддержку контроллеров", {**state, "controller": True}))
        if not state.get("multi"):
            candidates.append(("Добавить мультиплеерный режим", {**state, "multi": True}))
        if state.get("earlyAccess"):
            candidates.append(("Выходить сразу в релиз 1.0 (без раннего доступа)", {**state, "earlyAccess": False}))
        wk = _to_float_or_nan(state.get("wishlistsK"))
        if np.isfinite(wk) and wk < 250.0:
            tw = max(20, int(round(wk * 2)))
            candidates.append((f"Удвоить вишлисты до {tw * 1000:,} шт.".replace(",", " "), {**state, "wishlistsK": tw}))
        vk = _to_float_or_nan(state.get("viewsK"))
        if np.isfinite(vk) and vk < 1000.0:
            tv = max(80, int(round(vk * 2)))
            candidates.append((f"Усилить охват трейлера до {tv * 1000:,}".replace(",", " "), {**state, "viewsK": tv}))
        lg = _to_float_or_nan(state.get("langs"))
        if np.isfinite(lg) and lg < 12.0:
            candidates.append(("Расширить локализацию до 12 языков", {**state, "langs": 12}))
        bk = _to_float_or_nan(state.get("budgetK"))
        if not state.get("indie") and not np.isfinite(bk):
            candidates.append(("Подтвердить бюджет издателя ($1 500 000)", {**state, "budgetK": 1500}))

        scored = []
        for label, next_state in candidates:
            next_p = predict_single(bundle, next_state, include_recs=False)["prob"]
            delta = next_p - prob
            if delta > 0.004:
                scored.append({"label": label, "delta": round(delta, 5), "nextState": next_state})
        scored.sort(key=lambda x: x["delta"], reverse=True)
        recommendations = scored[:3]

    return {
        "prob": round(prob, 6),
        "modelProbs": {
            "MP_PureLog_Pruned_HBI": round(p1, 5),
            "MP_Power_Pruned_HBI": round(p2, 5),
            "CatBoost_d2_EM": round(p3, 5),
            "CatBoost_d1_EM": round(p4, 5),
        },
        "percentile": percentile,
        "denom": round(denom, 5),
        "wishImputed": round(wish_imp, 1) if wish_imp is not None else None,
        "viewsImputed": round(views_imp, 1) if views_imp is not None else None,
        "contributions": contributions,
        "recommendations": recommendations,
        "engineMode": "4-MODEL V7",
    }


def predict_batch(bundle: dict, items: list[dict]) -> dict:
    if not items:
        return {"engineMode": "4-MODEL V7", "count": 0, "probs": []}
    if len(items) > 5000:
        raise ValueError("Batch limit exceeded (max 5000 rows)")

    n = len(items)
    genres = bundle["genres"]
    engines = bundle["engines"]
    g_map = {g: idx for idx, g in enumerate(genres)}
    e_map = {e: idx for idx, e in enumerate(engines)}

    raw_num = np.full((n, len(m.FULL_EM_NUM_COLS)), np.nan, dtype=np.float64)
    cg = np.full((n, len(genres)), np.nan, dtype=np.float64)
    ce = np.zeros((n, len(engines)), dtype=np.float64)
    indie_arr = np.zeros(n, dtype=np.float64)

    for i, st in enumerate(items):
        yr_v = _to_float_or_nan(st.get("year"))
        year_val = min(2026.0, max(2010.0, yr_v)) if np.isfinite(yr_v) else 2026.0
        age_v = _to_float_or_nan(st.get("age"))
        age_val = age_v if np.isfinite(age_v) else 12.0

        ind = 1.0 if st.get("indie") else 0.0
        indie_arr[i] = ind
        mul = 1.0 if st.get("multi") else 0.0
        ea = 1.0 if st.get("earlyAccess") else 0.0
        ctrl = 1.0 if st.get("controller") else 0.0

        raw_num[i, 0] = year_val
        raw_num[i, 1] = ind
        raw_num[i, 2] = _clean_bound(st.get("team"), m.FULL_EM_NUM_COLS[2])
        raw_num[i, 3] = _clean_bound(st.get("price"), m.FULL_EM_NUM_COLS[3])
        raw_num[i, 4] = mul
        raw_num[i, 5] = ea
        raw_num[i, 6] = ctrl
        raw_num[i, 7] = _clean_bound(st.get("langs"), m.FULL_EM_NUM_COLS[7])
        raw_num[i, 8] = _clean_bound(st.get("sizeGb"), m.FULL_EM_NUM_COLS[8])
        raw_num[i, 9] = _clean_bound(st.get("wishlistsK"), m.FULL_EM_NUM_COLS[9])
        raw_num[i, 10] = _clean_bound(st.get("viewsK"), m.FULL_EM_NUM_COLS[10])
        raw_num[i, 11] = age_val
        raw_num[i, 12] = _clean_bound(st.get("budgetK"), m.FULL_EM_NUM_COLS[12])

        g_val = st.get("genre") or None
        if g_val and g_val in g_map:
            cg[i, :] = 0.0
            cg[i, g_map[g_val]] = 1.0

        e_val = st.get("engine") or "Unity"
        if e_val in e_map:
            ce[i, e_map[e_val]] = 1.0

    log_num = raw_num.copy()
    for idx in POS_SKEWED_IDX:
        col = log_num[:, idx]
        mask = np.isfinite(col)
        log_num[mask, idx] = np.log(np.maximum(1e-6, col[mask]))
    p_mask = np.isfinite(log_num[:, PRICE_IDX_FULL])
    log_num[p_mask, PRICE_IDX_FULL] = np.log1p(np.maximum(0.0, log_num[p_mask, PRICE_IDX_FULL]))

    raw_num_p = raw_num[:, PROBIT_NUM_IDX]
    log_num_p = log_num[:, PROBIT_NUM_IDX]
    c_row = np.hstack([cg, ce])

    has_b = np.isfinite(raw_num[:, 12]).astype(np.float64)
    hb_s = ((has_b - bundle["hb_m"]) / bundle["hb_s"])[:, None]
    hbi_s = ((has_b * (1.0 - indie_arr) - bundle["hbi_m"]) / bundle["hbi_s"])[:, None]
    wish_na = (~np.isfinite(raw_num[:, 9])).astype(np.float64)[:, None]

    D_em_p = bundle["D_em_p"]

    raw_p = np.hstack([log_num_p, cg])
    Z_p = (raw_p - bundle["m_p"]) / bundle["s_p"]
    Z_hat1, pats1 = m.conditional_moments(Z_p, bundle["mu_p"], bundle["Sig_p"])
    p_usd = np.clip(np.expm1(Z_hat1[:, PRICE_IDX_P] * bundle["s_p"][PRICE_IDX_P] + bundle["m_p"][PRICE_IDX_P]), 0.0, 200.0)
    pl_s = ((p_usd - bundle["pl_m"]) / bundle["pl_s"])[:, None]

    Z_aug1 = np.hstack([Z_hat1, hbi_s, pl_s])
    p1_arr, _ = _predict_mp_batch(Z_aug1, pats1, D_em_p, bundle["w1"], bundle["b1"])

    pt_num = bundle["pt"].transform(raw_num_p)
    raw_pt = np.hstack([pt_num, cg])
    Z_pt = (raw_pt - bundle["m_pt"]) / bundle["s_pt"]
    Z_hat2, pats2 = m.conditional_moments(Z_pt, bundle["mu_pt"], bundle["Sig_pt"])
    Z_aug2 = np.hstack([Z_hat2, hbi_s, pl_s])
    p2_arr, _ = _predict_mp_batch(Z_aug2, pats2, D_em_p, bundle["w2"], bundle["b2"])

    raw_f = np.hstack([log_num, c_row])
    Z_f = (raw_f - bundle["m_f"]) / bundle["s_f"]
    Z_hat_f, _ = m.conditional_moments(Z_f, bundle["mu_f"], bundle["Sig_f"])
    cb_mat = np.hstack([Z_hat_f[:, bundle["no_b_num_idx"]], hb_s, wish_na])
    p3_arr = bundle["cb2"].predict_proba(cb_mat)[:, 1]
    p4_arr = bundle["cb1"].predict_proba(cb_mat)[:, 1]

    W = bundle["weights"]
    probs = norm.cdf(
        W["MP_PureLog_Pruned_HBI"] * _to_probit(p1_arr)
        + W["MP_Power_Pruned_HBI"] * _to_probit(p2_arr)
        + W["CatBoost_d2_EM"] * _to_probit(p3_arr)
        + W["CatBoost_d1_EM"] * _to_probit(p4_arr)
    )
    return {
        "engineMode": "4-MODEL V7",
        "count": n,
        "probs": [round(float(x), 6) for x in probs],
    }


def _col_letters_to_idx(ref: str) -> int:
    col = 0
    for ch in ref:
        if "A" <= ch <= "Z":
            col = col * 26 + (ord(ch) - ord("A") + 1)
        elif "a" <= ch <= "z":
            col = col * 26 + (ord(ch) - ord("a") + 1)
        else:
            break
    return max(0, col - 1)


def _parse_xlsx_bytes(raw: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = set(zf.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root:
                if si.tag.rsplit("}", 1)[-1] == "si":
                    parts = [el.text for el in si.iter() if el.tag.rsplit("}", 1)[-1] == "t" and el.text is not None]
                    shared.append("".join(parts))

        sheet_name = None
        if "xl/worksheets/sheet1.xml" in names:
            sheet_name = "xl/worksheets/sheet1.xml"
        else:
            sheets = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            if sheets:
                sheet_name = sheets[0]
        if not sheet_name:
            return {"headers": [], "rows": []}

        ws_root = ET.fromstring(zf.read(sheet_name))
        raw_rows = []
        max_cols = 0
        for row_el in ws_root.iter():
            if row_el.tag.rsplit("}", 1)[-1] != "row":
                continue
            vals = {}
            next_col = 0
            for c_el in row_el:
                if c_el.tag.rsplit("}", 1)[-1] != "c":
                    continue
                ref = c_el.attrib.get("r", "")
                c_idx = _col_letters_to_idx(ref) if ref and ref[0].isalpha() else next_col
                next_col = c_idx + 1
                ctype = c_el.attrib.get("t", "")
                cell_val = ""
                if ctype == "s":
                    v_el = next((ch for ch in c_el if ch.tag.rsplit("}", 1)[-1] == "v"), None)
                    if v_el is not None and v_el.text is not None:
                        si_idx = int(v_el.text)
                        cell_val = shared[si_idx] if 0 <= si_idx < len(shared) else ""
                elif ctype == "inlineStr":
                    is_el = next((ch for ch in c_el if ch.tag.rsplit("}", 1)[-1] == "is"), None)
                    if is_el is not None:
                        parts = [el.text for el in is_el.iter() if el.tag.rsplit("}", 1)[-1] == "t" and el.text is not None]
                        cell_val = "".join(parts)
                elif ctype == "b":
                    v_el = next((ch for ch in c_el if ch.tag.rsplit("}", 1)[-1] == "v"), None)
                    cell_val = "1" if (v_el is not None and v_el.text == "1") else "0"
                else:
                    v_el = next((ch for ch in c_el if ch.tag.rsplit("}", 1)[-1] == "v"), None)
                    if v_el is not None and v_el.text is not None:
                        cell_val = v_el.text
                vals[c_idx] = cell_val
                if c_idx + 1 > max_cols:
                    max_cols = c_idx + 1
            if vals:
                row_list = [vals.get(i, "") for i in range(max_cols)]
                if any(str(x).strip() != "" for x in row_list):
                    raw_rows.append(row_list)

        if len(raw_rows) < 2:
            return {"headers": [], "rows": []}
        headers = [str(x).strip() for x in raw_rows[0]]
        w = len(headers)
        rows = [[str(r[i]).strip() if i < len(r) else "" for i in range(w)] for r in raw_rows[1:]]
        return {"headers": headers, "rows": rows}


class IPv6HTTPServer(ThreadingHTTPServer):

    address_family = socket.AF_INET6


def make_handler(bundle: dict):
    class HitboxHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/hitbox.html", "/index.html"):
                data = HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/health":
                self._send_json(200, {"status": "ok", "models": 4, "version": CACHE_VERSION})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            path = self.path.split("?")[0]
            if path == "/api/predict":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = self.rfile.read(length).decode("utf-8")
                    state = json.loads(body) if body else {}
                    res = predict_single(bundle, state, include_recs=True)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
            elif path == "/api/predict_batch":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > 10 * 1024 * 1024:
                        raise ValueError("Payload too large (max 10 MB)")
                    body = self.rfile.read(length).decode("utf-8")
                    payload = json.loads(body) if body else {}
                    items = payload.get("items", []) if isinstance(payload, dict) else []
                    res = predict_batch(bundle, items)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
            elif path == "/api/parse_xlsx":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > 15 * 1024 * 1024:
                        raise ValueError("Payload too large (max 15 MB)")
                    raw = self.rfile.read(length)
                    res = _parse_xlsx_bytes(raw)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, fmt, *args):
            pass

    return HitboxHandler


def main():
    parser = argparse.ArgumentParser(description="Локальный сервер Хитбокс")
    parser.add_argument("--port", type=int, default=8000, help="Порт сервера (по умолчанию 8000)")
    parser.add_argument("--retrain", action="store_true", help="Переобучить и перезаписать кэш ансамбля")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер автоматически")
    args = parser.parse_args()

    bundle = load_or_train_ensemble(retrain=args.retrain)
    handler_cls = make_handler(bundle)

    s4 = ThreadingHTTPServer(("127.0.0.1", args.port), handler_cls)
    threads = [threading.Thread(target=s4.serve_forever, daemon=True)]
    try:
        s6 = IPv6HTTPServer(("::1", args.port), handler_cls)
        threads.append(threading.Thread(target=s6.serve_forever, daemon=True))
    except OSError:
        s6 = None

    for t in threads:
        t.start()

    url = f"http://localhost:{args.port}"
    print(f"[READY] Хитбокс (4 модели v7) запущен: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        print("\n[STOP] Сервер остановлен.", flush=True)


if __name__ == "__main__":
    main()
