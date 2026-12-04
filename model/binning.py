import pandas as pd
import numpy as np


def make_bins(s: pd.Series, n_bins: int = 5) -> pd.Series:

    # Числовые (>10 уникальных) -> квантильные бины, NaN = MISSING
    # Категориальные и малочисленные -> значения, редкие (<5%) = OTHER, NaN = MISSING

    # Если данные - числовые и представлены более чем десятью числами
    if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 10:
        binned = pd.qcut(s, q=n_bins, duplicates="drop").astype(str)
        return binned.where(s.notna(), "MISSING")

    # Для категориальных данных
    s = s.fillna("MISSING").astype(str)
    rare = s.value_counts(normalize=True).loc[lambda x: x < 0.05].index
    return s.where(~s.isin(rare), "OTHER")


def woe_iv(df, col, target = "TARGET"):

    # WoE по бинам и IV признака

    t = pd.DataFrame({"bin": make_bins(df[col]), "y": df[target]})
    g = t.groupby("bin")["y"].agg(total="count", defaults="sum")
    g["good"] = g["total"] - g["defaults"]

    bad = (g["defaults"] / g["defaults"].sum()).replace(0, 1e-4)  
    good = (g["good"] / g["good"].sum()).replace(0, 1e-4)

    g["WoE"] = np.log(good / bad)
    g["IV"] = (good - bad) * g["WoE"]
    g["%_sample"] = (g["total"] / len(df) * 100).round(1)
    return g["IV"].sum(), g


def fit_binning(s: pd.Series, n_bins: int = 5):

    # Учит бины на train. Возвращает функцию для любых новых данных
    if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 10:
        edges = np.unique(np.quantile(s.dropna(), np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        return lambda x: pd.cut(x, edges).astype(str).where(x.notna(), "MISSING")
    s = s.fillna("MISSING").astype(str)
    keep = s.value_counts(normalize=True).loc[lambda x: x >= 0.05].index
    return lambda x: x.fillna("MISSING").astype(str).where(lambda v: v.isin(keep), "OTHER")


def fit_woe(s: pd.Series, y: pd.Series, n_bins: int = 5):

    # Возвращает (функцию биннинга, карту bin -> WoE)
    # Обучена на train
    apply_bin = fit_binning(s, n_bins)
    g = pd.DataFrame({"bin": apply_bin(s), "y": y}).groupby("bin")["y"].agg(total="count", bad="sum")
    g["good"] = g["total"] - g["bad"]
    bad_d = (g["bad"] / g["bad"].sum()).replace(0, 1e-4)
    good_d = (g["good"] / g["good"].sum()).replace(0, 1e-4)
    return apply_bin, np.log(good_d / bad_d)