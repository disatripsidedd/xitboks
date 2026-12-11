import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, PowerTransformer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = DEFAULT_BASE_DIR / "case3-game"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"

ID_COL = "id"
TARGET_COL = "target"
WISH_COL = "Добавления в список желаемого (тыс.)"
PRICE_COL = "Цена в долларах"
BUDGET_COL = "Бюджет издателя (тыс.)"
CAT_COLS = ["Жанр", "Игровой движок"]

CORE_NUM_COLS = [
    "Год выпуска",
    "Инди-игра",
    "Размер команды",
    "Цена в долларах",
    "Многопользовательский режим",
    "Ранний доступ",
    "Поддержка контроллеров",
    "Количество поддерживаемых языков",
    "Размер игры (ГБ)",
    "Добавления в список желаемого (тыс.)",
    "Просмотры трейлера (тыс.)",
    "Возрастное ограничение",
]

FULL_EM_NUM_COLS = CORE_NUM_COLS + [BUDGET_COL]
PROBIT_DROP_COLS = {"Год выпуска", "Возрастное ограничение", BUDGET_COL}
PROBIT_NUM_COLS = [c for c in FULL_EM_NUM_COLS if c not in PROBIT_DROP_COLS]

POS_SKEWED_COLS = [
    "Размер команды",
    "Количество поддерживаемых языков",
    "Размер игры (ГБ)",
    "Добавления в список желаемого (тыс.)",
    "Просмотры трейлера (тыс.)",
    "Бюджет издателя (тыс.)",
]
SKEWED_COLS = POS_SKEWED_COLS + [PRICE_COL]

ANOMALY_BOUNDS = {
    "Год выпуска": (2010.0, 2026.0),
    "Размер команды": (1.0, 1000.0),
    "Цена в долларах": (0.0, 200.0),
    "Количество поддерживаемых языков": (1.0, 100.0),
    "Размер игры (ГБ)": (0.05, 500.0),
    "Добавления в список желаемого (тыс.)": (0.0, 5000.0),
    "Просмотры трейлера (тыс.)": (0.0, 100000.0),
}

BLEND_WEIGHTS = {
    "MP_PureLog_Pruned_HBI": 0.60,
    "MP_Power_Pruned_HBI": 0.20,
    "CatBoost_d2_EM": 0.10,
    "CatBoost_d1_EM": 0.10,
}


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FULL_EM_NUM_COLS + CAT_COLS].copy()
    for col, (lo, hi) in ANOMALY_BOUNDS.items():
        if col in out.columns:
            bad = (out[col] < lo) | (out[col] > hi)
            out.loc[bad, col] = np.nan
    return out


def apply_pure_log(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in POS_SKEWED_COLS:
        if c in out.columns:
            out[c] = np.log(out[c].clip(lower=1e-6))
    if PRICE_COL in out.columns:
        out[PRICE_COL] = np.log1p(out[PRICE_COL].clip(lower=0.0))
    return out


def fit_gaussian_em(Z: np.ndarray, n_iter: int = 25, reg: float = 2e-3) -> tuple[np.ndarray, np.ndarray]:
    N, D = Z.shape
    obs_mask = ~np.isnan(Z)
    mu = np.nanmean(Z, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    Z_fill = np.where(obs_mask, Z, mu[None, :])
    Sigma = np.cov(Z_fill.T) + reg * np.eye(D)

    pat_groups: dict[tuple[bool, ...], list[int]] = {}
    for idx, row in enumerate(obs_mask):
        pat_groups.setdefault(tuple(row), []).append(idx)
    pat_list = [(np.array(k, dtype=bool), np.array(idxs, dtype=int)) for k, idxs in pat_groups.items()]

    for _ in range(n_iter):
        Z_exp = Z_fill.copy()
        cov_add = np.zeros((D, D), dtype=np.float64)
        for obs, idxs in pat_list:
            mis = ~obs
            if not mis.any():
                continue
            S_oo = Sigma[np.ix_(obs, obs)]
            S_mo = Sigma[np.ix_(mis, obs)]
            S_mm = Sigma[np.ix_(mis, mis)]
            B = np.linalg.solve(S_oo, S_mo.T).T
            Z_o = Z[np.ix_(idxs, obs)]
            Z_exp[np.ix_(idxs, mis)] = mu[mis] + (Z_o - mu[obs]) @ B.T
            cov_add[np.ix_(mis, mis)] += len(idxs) * (S_mm - B @ S_mo.T)

        mu = Z_exp.mean(axis=0)
        diff = Z_exp - mu
        Sigma = (diff.T @ diff + cov_add) / N + reg * np.eye(D)

    return mu, Sigma


def conditional_moments(Z: np.ndarray, mu: np.ndarray, Sigma: np.ndarray):
    obs_mask = ~np.isnan(Z)
    Z_hat = Z.copy()

    pat_groups: dict[tuple[bool, ...], list[int]] = {}
    for idx, row in enumerate(obs_mask):
        pat_groups.setdefault(tuple(row), []).append(idx)

    pat_entries = []
    for k, idxs in pat_groups.items():
        obs = np.array(k, dtype=bool)
        mis = ~obs
        idxs_arr = np.array(idxs, dtype=int)
        if not mis.any():
            pat_entries.append((idxs_arr, mis, None))
        else:
            S_oo = Sigma[np.ix_(obs, obs)]
            S_mo = Sigma[np.ix_(mis, obs)]
            S_mm = Sigma[np.ix_(mis, mis)]
            B = np.linalg.solve(S_oo, S_mo.T).T
            Z_o = Z[np.ix_(idxs_arr, obs)]
            Z_hat[np.ix_(idxs_arr, mis)] = mu[mis] + (Z_o - mu[obs]) @ B.T
            pat_entries.append((idxs_arr, mis, S_mm - B @ S_mo.T))

    return Z_hat, pat_entries


def fit_predict_marginal_probit(
    Z_tr_aug: np.ndarray,
    y_tr: np.ndarray,
    tr_pats: list,
    D_em: int,
    Z_va_aug: np.ndarray,
    va_pats: list,
    Z_te_aug: np.ndarray,
    te_pats: list,
    l2: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, D = Z_tr_aug.shape
    y_f = y_tr.astype(np.float64)

    def loss_and_grad(params: np.ndarray):
        w = params[:D]
        b = params[D]
        w_em = w[:D_em]

        z_mean = Z_tr_aug @ w + b
        denom = np.ones(N, dtype=np.float64)
        for idxs, mis, S_c in tr_pats:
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
        grad_w = (Z_tr_aug.T @ (g / denom)) / N + (l2 / N) * w

        for idxs, mis, S_c in tr_pats:
            if S_c is not None:
                coeff = float(np.sum((g[idxs] * z_mean[idxs]) / (denom[idxs] ** 3))) / N
                grad_w[:D_em][mis] -= coeff * (S_c @ w_em[mis])

        grad = np.empty(D + 1, dtype=np.float64)
        grad[:D] = grad_w
        grad[D] = grad_b
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(D + 1), jac=True, method="L-BFGS-B", options={"maxiter": 400})
    w, b = res.x[:D], res.x[D]
    w_em = w[:D_em]

    def _pred(Z_aug, pats):
        zm = Z_aug @ w + b
        den = np.ones(len(Z_aug), dtype=np.float64)
        for idxs, mis, S_c in pats:
            if S_c is not None:
                wm = w_em[mis]
                den[idxs] = np.sqrt(1.0 + max(0.0, float(wm @ S_c @ wm)))
        return norm.cdf(zm / den)

    return _pred(Z_va_aug, va_pats), _pred(Z_te_aug, te_pats), w


def encode_cats_symmetric(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    g_na_tr = tr_df["Жанр"].isna().values
    g_na_va = va_df["Жанр"].isna().values
    g_na_te = te_df["Жанр"].isna().values

    ohe_g = OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False)
    ohe_g.fit(tr_df.loc[~g_na_tr, ["Жанр"]])
    fallback_g = str(tr_df.loc[~g_na_tr, "Жанр"].iloc[0])

    cg_tr = ohe_g.transform(tr_df[["Жанр"]].fillna(fallback_g))
    cg_va = ohe_g.transform(va_df[["Жанр"]].fillna(fallback_g))
    cg_te = ohe_g.transform(te_df[["Жанр"]].fillna(fallback_g))
    cg_tr[g_na_tr] = np.nan
    cg_va[g_na_va] = np.nan
    cg_te[g_na_te] = np.nan

    ohe_e = OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False)
    ce_tr = ohe_e.fit_transform(tr_df[["Игровой движок"]].fillna("Missing"))
    ce_va = ohe_e.transform(va_df[["Игровой движок"]].fillna("Missing"))
    ce_te = ohe_e.transform(te_df[["Игровой движок"]].fillna("Missing"))

    names = list(ohe_g.get_feature_names_out(["Жанр"])) + list(ohe_e.get_feature_names_out(["Игровой движок"]))
    return np.hstack([cg_tr, ce_tr]), np.hstack([cg_va, ce_va]), np.hstack([cg_te, ce_te]), names


def resolve_data_dir(data_dir: Path | None) -> Path:
    if data_dir is not None:
        if not (data_dir / "train.csv").is_file():
            raise FileNotFoundError(f"train.csv not found in specified --data-dir: {data_dir}")
        return data_dir

    for candidate in (DEFAULT_DATA_DIR, SCRIPT_DIR):
        if (candidate / "train.csv").is_file():
            return candidate

    raise FileNotFoundError(
        f"train.csv not found in {DEFAULT_DATA_DIR} or next to script ({SCRIPT_DIR}). Pass --data-dir explicitly."
    )


def find_sample_submission(data_dir: Path, explicit_path: Path | None = None) -> Path:
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Specified --sample-submission not found: {explicit_path}")
        return explicit_path

    candidates = sorted(data_dir.glob("sample_submission*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No sample_submission*.csv found in {data_dir}")
    if len(candidates) > 1:
        names = ", ".join(c.name for c in candidates)
        raise ValueError(
            f"Multiple sample_submission*.csv files found in {data_dir}: [{names}]. "
            f"Pass --sample-submission explicitly to select one."
        )
    return candidates[0]


def fit_catboost_leakage_free(
    cb_tr: np.ndarray,
    y_tr: np.ndarray,
    depth: int,
    learning_rate: float,
    seed: int,
) -> tuple[CatBoostClassifier, int]:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    in_tr, in_va = next(sss.split(cb_tr, y_tr))

    probe = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        iterations=2500,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=15.0,
        subsample=0.8,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    probe.fit(
        cb_tr[in_tr],
        y_tr[in_tr],
        eval_set=(cb_tr[in_va], y_tr[in_va]),
        early_stopping_rounds=120,
        verbose=False,
    )
    best_iter = max(50, int(probe.get_best_iteration()) + 1)

    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=best_iter,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=15.0,
        subsample=0.8,
        random_seed=seed,
        use_best_model=False,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(cb_tr, y_tr, verbose=False)
    return model, best_iter


def save_and_validate_submission(
    test_ids: np.ndarray,
    preds: np.ndarray,
    sample_sub_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    sample = pd.read_csv(sample_sub_path)
    sub = pd.DataFrame({
        ID_COL: np.asarray(test_ids),
        TARGET_COL: np.asarray(preds, dtype=np.float64),
    })

    assert list(sub.columns) == list(sample.columns), f"Columns mismatch: {sub.columns} vs {sample.columns}"
    assert len(sub) == len(sample), f"Row count mismatch: {len(sub)} vs {len(sample)}"
    assert (sub[ID_COL].values == sample[ID_COL].values).all(), "ID mismatch with sample submission!"
    assert not sub[TARGET_COL].isna().any(), "NaN values found in predictions!"
    assert np.isfinite(sub[TARGET_COL].values).all(), "Infinite values found in predictions!"
    assert (sub[TARGET_COL] >= 0.0).all() and (sub[TARGET_COL] <= 1.0).all(), "Predictions outside [0, 1]!"
    assert sub[TARGET_COL].std() > 1e-4, "Predictions appear constant!"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_path, index=False)
    print(
        f"[OK] Saved valid submission to {output_path} | "
        f"rows={len(sub)}, min={sub[TARGET_COL].min():.4f}, "
        f"mean={sub[TARGET_COL].mean():.4f}, max={sub[TARGET_COL].max():.4f}, "
        f"std={sub[TARGET_COL].std():.4f}",
        flush=True,
    )
    return sub


def run_pipeline(
    data_dir: Path | None,
    output_dir: Path,
    sample_submission: Path | None = None,
    n_splits: int = 10,
    n_repeats: int = 5,
    seed: int = 42,
) -> None:
    resolved_data_dir = resolve_data_dir(data_dir)
    sample_sub_path = find_sample_submission(resolved_data_dir, explicit_path=sample_submission)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(resolved_data_dir / "train.csv")
    test_raw = pd.read_csv(resolved_data_dir / "test.csv")

    y = train_raw[TARGET_COL].values
    test_ids = test_raw[ID_COL].values

    X_raw = clean_raw(train_raw)
    X_te_raw = clean_raw(test_raw)
    X_log = apply_pure_log(X_raw)
    X_te_log = apply_pure_log(X_te_raw)

    has_b_tr_all = X_raw[BUDGET_COL].notna().astype(np.float64).values
    has_b_te = X_te_raw[BUDGET_COL].notna().astype(np.float64).values
    ind_tr_all = X_raw["Инди-игра"].values.astype(np.float64)
    ind_te = X_te_raw["Инди-игра"].values.astype(np.float64)
    w_na_tr_all = X_raw[WISH_COL].isna().astype(np.float64).values
    w_na_te = X_te_raw[WISH_COL].isna().astype(np.float64).values

    model_names = list(BLEND_WEIGHTS.keys())
    total_folds = n_splits * n_repeats
    oof_preds = {m: np.zeros(len(X_raw), dtype=np.float64) for m in model_names}
    test_preds = {m: np.zeros(len(X_te_raw), dtype=np.float64) for m in model_names}

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    probit_coefs_list: list[np.ndarray] = []
    probit_feat_names: list[str] | None = None
    cb_imp_list: list[np.ndarray] = []
    cb_feat_names: list[str] | None = None
    cb2_iters: list[int] = []
    cb1_iters: list[int] = []

    p_idx_p = PROBIT_NUM_COLS.index(PRICE_COL)
    budget_idx_full = FULL_EM_NUM_COLS.index(BUDGET_COL)
    no_b_num_idx: list[int] | None = None

    print(
        f"Data loaded from {resolved_data_dir}: train={train_raw.shape}, test={test_raw.shape} | "
        f"Starting v7 Hybrid {n_repeats}x{n_splits}-Fold CV ({total_folds} folds)...",
        flush=True,
    )

    for fold, (tr_idx, va_idx) in enumerate(rskf.split(X_raw, y)):
        y_tr = y[tr_idx]

        hb_m, hb_s = has_b_tr_all[tr_idx].mean(), has_b_tr_all[tr_idx].std() + 1e-6
        hb_tr_s = (has_b_tr_all[tr_idx] - hb_m) / hb_s
        hb_va_s = (has_b_tr_all[va_idx] - hb_m) / hb_s
        hb_te_s = (has_b_te - hb_m) / hb_s

        hbi_tr_r = has_b_tr_all[tr_idx] * (1.0 - ind_tr_all[tr_idx])
        hbi_va_r = has_b_tr_all[va_idx] * (1.0 - ind_tr_all[va_idx])
        hbi_te_r = has_b_te * (1.0 - ind_te)
        hbi_m, hbi_s = hbi_tr_r.mean(), hbi_tr_r.std() + 1e-6
        hbi_tr_s = (hbi_tr_r - hbi_m) / hbi_s
        hbi_va_s = (hbi_va_r - hbi_m) / hbi_s
        hbi_te_s = (hbi_te_r - hbi_m) / hbi_s

        c_tr_full, c_va_full, c_te_full, cat_names = encode_cats_symmetric(
            X_log.iloc[tr_idx], X_log.iloc[va_idx], X_te_log
        )
        keep_no_eng = [i for i, n in enumerate(cat_names) if not n.startswith("Игровой движок")]
        genre_names = [cat_names[i] for i in keep_no_eng]
        c_tr_p = c_tr_full[:, keep_no_eng]
        c_va_p = c_va_full[:, keep_no_eng]
        c_te_p = c_te_full[:, keep_no_eng]

        raw_tr_p = np.hstack([X_log.iloc[tr_idx][PROBIT_NUM_COLS].values, c_tr_p])
        raw_va_p = np.hstack([X_log.iloc[va_idx][PROBIT_NUM_COLS].values, c_va_p])
        raw_te_p = np.hstack([X_te_log[PROBIT_NUM_COLS].values, c_te_p])

        m_p = np.nanmean(raw_tr_p, axis=0)
        s_p = np.nanstd(raw_tr_p, axis=0)
        s_p[s_p < 1e-6] = 1.0
        Z_tr_p = (raw_tr_p - m_p) / s_p
        Z_va_p = (raw_va_p - m_p) / s_p
        Z_te_p = (raw_te_p - m_p) / s_p

        mu_p, Sig_p = fit_gaussian_em(Z_tr_p, n_iter=25, reg=2e-3)
        Z_tr_ph, pat_tr_p = conditional_moments(Z_tr_p, mu_p, Sig_p)
        Z_va_ph, pat_va_p = conditional_moments(Z_va_p, mu_p, Sig_p)
        Z_te_ph, pat_te_p = conditional_moments(Z_te_p, mu_p, Sig_p)

        p_tr_usd = np.clip(np.expm1(Z_tr_ph[:, p_idx_p] * s_p[p_idx_p] + m_p[p_idx_p]), 0.0, 200.0)
        p_va_usd = np.clip(np.expm1(Z_va_ph[:, p_idx_p] * s_p[p_idx_p] + m_p[p_idx_p]), 0.0, 200.0)
        p_te_usd = np.clip(np.expm1(Z_te_ph[:, p_idx_p] * s_p[p_idx_p] + m_p[p_idx_p]), 0.0, 200.0)
        pl_m, pl_s = p_tr_usd.mean(), p_tr_usd.std() + 1e-6
        pl_tr_s = (p_tr_usd - pl_m) / pl_s
        pl_va_s = (p_va_usd - pl_m) / pl_s
        pl_te_s = (p_te_usd - pl_m) / pl_s

        D_p = Z_tr_p.shape[1]
        p_va_mp1, p_te_mp1, w_mp1 = fit_predict_marginal_probit(
            np.hstack([Z_tr_ph, hbi_tr_s[:, None], pl_tr_s[:, None]]), y_tr, pat_tr_p, D_p,
            np.hstack([Z_va_ph, hbi_va_s[:, None], pl_va_s[:, None]]), pat_va_p,
            np.hstack([Z_te_ph, hbi_te_s[:, None], pl_te_s[:, None]]), pat_te_p,
            l2=15.0,
        )
        oof_preds["MP_PureLog_Pruned_HBI"][va_idx] += p_va_mp1 / n_repeats
        test_preds["MP_PureLog_Pruned_HBI"] += p_te_mp1 / total_folds
        probit_coefs_list.append(w_mp1)
        if probit_feat_names is None:
            probit_feat_names = PROBIT_NUM_COLS + genre_names + ["has_budget_x_non_indie", "price_usd_linear"]

        pt = PowerTransformer(method="yeo-johnson")
        pt_num_tr = pt.fit_transform(X_raw.iloc[tr_idx][PROBIT_NUM_COLS].values)
        pt_num_va = pt.transform(X_raw.iloc[va_idx][PROBIT_NUM_COLS].values)
        pt_num_te = pt.transform(X_te_raw[PROBIT_NUM_COLS].values)

        raw_tr_pt = np.hstack([pt_num_tr, c_tr_p])
        raw_va_pt = np.hstack([pt_num_va, c_va_p])
        raw_te_pt = np.hstack([pt_num_te, c_te_p])

        m_pt = np.nanmean(raw_tr_pt, axis=0)
        s_pt = np.nanstd(raw_tr_pt, axis=0)
        s_pt[s_pt < 1e-6] = 1.0
        Z_tr_pt = (raw_tr_pt - m_pt) / s_pt
        Z_va_pt = (raw_va_pt - m_pt) / s_pt
        Z_te_pt = (raw_te_pt - m_pt) / s_pt

        mu_pt, Sig_pt = fit_gaussian_em(Z_tr_pt, n_iter=25, reg=2e-3)
        Z_tr_pth, pat_tr_pt = conditional_moments(Z_tr_pt, mu_pt, Sig_pt)
        Z_va_pth, pat_va_pt = conditional_moments(Z_va_pt, mu_pt, Sig_pt)
        Z_te_pth, pat_te_pt = conditional_moments(Z_te_pt, mu_pt, Sig_pt)

        p_va_mp2, p_te_mp2, _ = fit_predict_marginal_probit(
            np.hstack([Z_tr_pth, hbi_tr_s[:, None], pl_tr_s[:, None]]), y_tr, pat_tr_pt, D_p,
            np.hstack([Z_va_pth, hbi_va_s[:, None], pl_va_s[:, None]]), pat_va_pt,
            np.hstack([Z_te_pth, hbi_te_s[:, None], pl_te_s[:, None]]), pat_te_pt,
            l2=15.0,
        )
        oof_preds["MP_Power_Pruned_HBI"][va_idx] += p_va_mp2 / n_repeats
        test_preds["MP_Power_Pruned_HBI"] += p_te_mp2 / total_folds

        raw_tr_f = np.hstack([X_log.iloc[tr_idx][FULL_EM_NUM_COLS].values, c_tr_full])
        raw_va_f = np.hstack([X_log.iloc[va_idx][FULL_EM_NUM_COLS].values, c_va_full])
        raw_te_f = np.hstack([X_te_log[FULL_EM_NUM_COLS].values, c_te_full])

        m_f = np.nanmean(raw_tr_f, axis=0)
        s_f = np.nanstd(raw_tr_f, axis=0)
        s_f[s_f < 1e-6] = 1.0
        Z_tr_f = (raw_tr_f - m_f) / s_f
        Z_va_f = (raw_va_f - m_f) / s_f
        Z_te_f = (raw_te_f - m_f) / s_f

        mu_f, Sig_f = fit_gaussian_em(Z_tr_f, n_iter=25, reg=2e-3)
        Z_tr_fh, _ = conditional_moments(Z_tr_f, mu_f, Sig_f)
        Z_va_fh, _ = conditional_moments(Z_va_f, mu_f, Sig_f)
        Z_te_fh, _ = conditional_moments(Z_te_f, mu_f, Sig_f)

        if no_b_num_idx is None:
            no_b_num_idx = [i for i in range(Z_tr_f.shape[1]) if i != budget_idx_full]
            cb_feat_names = (
                [c for c in FULL_EM_NUM_COLS if c != BUDGET_COL] + cat_names + ["has_budget", "wish_is_na"]
            )

        cb_tr = np.hstack([Z_tr_fh[:, no_b_num_idx], hb_tr_s[:, None], w_na_tr_all[tr_idx][:, None]])
        cb_va = np.hstack([Z_va_fh[:, no_b_num_idx], hb_va_s[:, None], w_na_tr_all[va_idx][:, None]])
        cb_te = np.hstack([Z_te_fh[:, no_b_num_idx], hb_te_s[:, None], w_na_te[:, None]])

        cb2, it2 = fit_catboost_leakage_free(cb_tr, y_tr, depth=2, learning_rate=0.025, seed=seed + fold)
        cb2_iters.append(it2)
        oof_preds["CatBoost_d2_EM"][va_idx] += cb2.predict_proba(cb_va)[:, 1] / n_repeats
        test_preds["CatBoost_d2_EM"] += cb2.predict_proba(cb_te)[:, 1] / total_folds
        cb_imp_list.append(cb2.get_feature_importance())

        cb1, it1 = fit_catboost_leakage_free(cb_tr, y_tr, depth=1, learning_rate=0.03, seed=seed + fold)
        cb1_iters.append(it1)
        oof_preds["CatBoost_d1_EM"][va_idx] += cb1.predict_proba(cb_va)[:, 1] / n_repeats
        test_preds["CatBoost_d1_EM"] += cb1.predict_proba(cb_te)[:, 1] / total_folds

        if (fold + 1) % 10 == 0 or (fold + 1) == total_folds:
            print(f"  Completed {fold + 1:2d}/{total_folds} folds", flush=True)

    print(f"\n=== INDIVIDUAL MODEL {n_repeats}x{n_splits}-FOLD OOF RESULTS ===")
    results = {}
    for m in model_names:
        p_m = oof_preds[m]
        auc = float(roc_auc_score(y, p_m))
        pauc10 = float(roc_auc_score(y, p_m, max_fpr=0.10))
        pr_auc = float(average_precision_score(y, p_m))
        ll = float(log_loss(y, p_m))
        brier = float(brier_score_loss(y, p_m))
        results[m] = {
            "roc_auc": round(auc, 5),
            "partial_roc_auc_fpr10": round(pauc10, 5),
            "pr_auc": round(pr_auc, 5),
            "log_loss": round(ll, 5),
            "brier_score": round(brier, 5),
        }
        print(
            f"  {m:22s}: ROC-AUC = {auc:.5f} | FPR<=10% = {pauc10:.5f} | "
            f"PR-AUC = {pr_auc:.5f} | LogLoss = {ll:.5f} | Brier = {brier:.5f}"
        )

    def to_probit(p: np.ndarray) -> np.ndarray:
        return norm.ppf(np.clip(p, 1e-6, 1.0 - 1e-6))

    oof_eq = norm.cdf(sum(0.25 * to_probit(oof_preds[m]) for m in model_names))
    eq_auc = float(roc_auc_score(y, oof_eq))
    eq_ll = float(log_loss(y, oof_eq))

    oof_blend = norm.cdf(sum(BLEND_WEIGHTS[m] * to_probit(oof_preds[m]) for m in model_names))
    test_blend = norm.cdf(sum(BLEND_WEIGHTS[m] * to_probit(test_preds[m]) for m in model_names))

    blend_auc = float(roc_auc_score(y, oof_blend))
    blend_pauc10 = float(roc_auc_score(y, oof_blend, max_fpr=0.10))
    blend_pr_auc = float(average_precision_score(y, oof_blend))
    blend_ll = float(log_loss(y, oof_blend))
    blend_brier = float(brier_score_loss(y, oof_blend))

    print(f"\n  Equal Average (0.25 x 4, Probit) : ROC-AUC = {eq_auc:.5f} | LogLoss = {eq_ll:.5f}")
    print(f"  CatBoost inner-val median iters  : d2 = {int(np.median(cb2_iters))}, d1 = {int(np.median(cb1_iters))}")
    print(
        f">>> FINAL V7 HYBRID CALIBRATED PROBIT BLEND: ROC-AUC = {blend_auc:.5f} | "
        f"FPR<=10% = {blend_pauc10:.5f} | PR-AUC = {blend_pr_auc:.5f} | "
        f"LogLoss = {blend_ll:.5f} | Brier = {blend_brier:.5f}"
    )

    save_and_validate_submission(test_ids, test_blend, sample_sub_path, output_dir / "submission_final.csv")
    save_and_validate_submission(test_ids, test_blend, sample_sub_path, output_dir / "submission.csv")

    mean_coefs = np.mean(probit_coefs_list, axis=0)
    coef_df = pd.DataFrame({"feature": probit_feat_names, "coef": mean_coefs, "abs_coef": np.abs(mean_coefs)})
    coef_df = coef_df.sort_values("abs_coef", ascending=False)
    coef_df.to_csv(output_dir / "logreg_coefficients.csv", index=False)

    mean_cb_imp = np.mean(cb_imp_list, axis=0)
    cb_df = pd.DataFrame({"feature": cb_feat_names, "importance": mean_cb_imp}).sort_values("importance", ascending=False)
    cb_df.to_csv(output_dir / "catboost_importance.csv", index=False)

    summary = {
        "version": "v7_hybrid_pruned_probit_em_50fold_clean",
        "seed": seed,
        "cv_scheme": f"{n_repeats}x{n_splits}-Fold RepeatedStratifiedKFold",
        "catboost_early_stopping": "inner 15% stratified split strictly inside tr_idx -> fixed iterations, use_best_model=False (cb_va never passed to .fit())",
        "catboost_median_iterations": {
            "CatBoost_d2_EM": int(np.median(cb2_iters)),
            "CatBoost_d1_EM": int(np.median(cb1_iters)),
        },
        "individual_oof": results,
        "equal_avg_oof": {"roc_auc": round(eq_auc, 5), "log_loss": round(eq_ll, 5)},
        "blend_weights": BLEND_WEIGHTS,
        "final_oof_auc": round(blend_auc, 5),
        "final_oof_partial_auc_fpr10": round(blend_pauc10, 5),
        "final_oof_pr_auc": round(blend_pr_auc, 5),
        "final_oof_logloss": round(blend_ll, 5),
        "final_oof_brier": round(blend_brier, 5),
    }
    with open(output_dir / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video Game Hit Prediction Pipeline (ROC-AUC)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with train/test CSVs")
    parser.add_argument("--sample-submission", type=Path, default=None, help="Explicit sample_submission CSV path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory path")
    parser.add_argument("--folds", type=int, default=10, help="StratifiedKFold splits")
    parser.add_argument("--repeats", type=int, default=5, help="CV repeats")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        sample_submission=args.sample_submission,
        n_splits=args.folds,
        n_repeats=args.repeats,
        seed=args.seed,
    )
