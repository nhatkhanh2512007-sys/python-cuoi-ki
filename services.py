"""Xu ly du lieu, mo hinh va bieu do cho 4 bai cuoi ki (code lay tu bao cao)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict

ROOT = Path(__file__).parent
DATA = ROOT / "data"
_CACHE: dict = {}


def _need(name: str) -> Path:
    p = DATA / name
    if not p.exists():
        raise FileNotFoundError(f"Thieu file data/{name}")
    return p


def png(fig, dpi=130) -> bytes:
    buf = BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ======================= BAI 2: BANG DIEU KHIEN CO PHIEU =======================
START_DATE = "2025-01-01"
COLS = ["Mo cua", "Phien 1", "Phien 2", "Phien 3", "Phien 4", "Phien 5", "Dong cua"]
GREEN, RED = "#2ca02c", "#d62728"
KINDS = ["Duong gia", "Nen (mo-dong, cao-thap)", "Vung cao-thap"]


def load_abc() -> pd.DataFrame:
    if "abc" in _CACHE:
        return _CACHE["abc"]
    df = pd.read_csv(_need("abc-12.csv"), header=None, names=COLS)
    df.index = pd.date_range(START_DATE, periods=len(df), freq="D", name="Ngay")
    df["Cao nhat"] = df[COLS].max(axis=1)
    df["Thap nhat"] = df[COLS].min(axis=1)
    df["Trung binh"] = df[COLS].mean(axis=1)
    df["Thay doi trong ngay (%)"] = (df["Dong cua"] / df["Mo cua"] - 1) * 100
    df["Bien dong ngay (%)"] = df["Dong cua"].pct_change() * 100
    _CACHE["abc"] = df
    return df


def abc_filter(start: str | None, end: str | None, month: int = 0) -> pd.DataFrame:
    df = load_abc()
    if month:
        df = df[df.index.month == month]
    lo = pd.to_datetime(start) if start else df.index[0]
    hi = pd.to_datetime(end) if end else df.index[-1]
    return df.loc[lo:hi]


def make_stats(d: pd.DataFrame) -> list[dict]:
    close = d["Dong cua"]
    rows = {
        "So ngay quan sat": len(d),
        "Gia dong cua dau ky": close.iloc[0],
        "Gia dong cua cuoi ky": close.iloc[-1],
        "Thay doi ca ky (%)": (close.iloc[-1] / close.iloc[0] - 1) * 100,
        "Gia cao nhat (moi phien)": d["Cao nhat"].max(),
        "  ... vao ngay (cao nhat)": d["Cao nhat"].idxmax().strftime("%d/%m/%Y"),
        "Gia thap nhat (moi phien)": d["Thap nhat"].min(),
        "  ... vao ngay (thap nhat)": d["Thap nhat"].idxmin().strftime("%d/%m/%Y"),
        "Gia dong cua trung binh": close.mean(),
        "Do bien dong (do lech chuan cua % bien dong ngay)": d["Bien dong ngay (%)"].std(),
        "So ngay tang (dong > mo)": int((d["Dong cua"] > d["Mo cua"]).sum()),
        "So ngay giam (dong < mo)": int((d["Dong cua"] < d["Mo cua"]).sum()),
    }
    out = []
    for k, v in rows.items():
        if isinstance(v, (float, np.floating)):
            v = "" if pd.isna(v) else f"{v:,.2f}"
        out.append({"name": k.strip(), "value": str(v)})
    return out


def table_rows(d: pd.DataFrame) -> dict:
    cols = COLS + ["Cao nhat", "Thap nhat", "Trung binh",
                   "Thay doi trong ngay (%)", "Bien dong ngay (%)"]
    shown = d[cols].round(2)
    rows = [[idx.strftime("%d/%m/%Y")] + [None if pd.isna(v) else float(v) for v in r]
            for idx, r in zip(shown.index, shown.values)]
    return {"columns": ["Ngay"] + cols, "rows": rows}


def draw_chart(d: pd.DataFrame, cols: list[str], kind: str, ma: int) -> bytes:
    fig, ax = plt.subplots(figsize=(11, 5))
    if kind == "Duong gia":
        for c in cols:
            ax.plot(d.index, d[c], lw=1.4, label=c)
    elif kind == "Nen (mo-dong, cao-thap)":
        up = d["Dong cua"] >= d["Mo cua"]
        color = np.where(up, GREEN, RED)
        ax.vlines(d.index, d["Thap nhat"], d["Cao nhat"], color=color, lw=0.8)
        body_low = d[["Mo cua", "Dong cua"]].min(axis=1)
        body_h = (d["Dong cua"] - d["Mo cua"]).abs()
        ax.bar(d.index, body_h, bottom=body_low, width=0.7, color=color)
        ax.plot([], [], color=GREEN, lw=6, label="Ngay tang")
        ax.plot([], [], color=RED, lw=6, label="Ngay giam")
    else:
        ax.fill_between(d.index, d["Thap nhat"], d["Cao nhat"], alpha=0.25,
                        label="Vung thap nhat - cao nhat")
        ax.plot(d.index, d["Dong cua"], lw=1.4, label="Dong cua")
    if ma and ma > 1:
        ax.plot(d.index, d["Dong cua"].rolling(ma).mean(), "k--", lw=1.6,
                label=f"Trung binh dong {ma} ngay (dong cua)")
    ax.set_title(f"Bien dong gia co phieu abc-12 ({d.index[0]:%d/%m/%Y} - {d.index[-1]:%d/%m/%Y})")
    ax.set_xlabel("Ngay")
    ax.set_ylabel("Gia")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig.autofmt_xdate()
    ax.legend(loc="best")
    return png(fig)


# ======================= BAI 3: HOI QUY CHOLESTEROL ============================
SPECS = {
    "Mo hinh 1: chol ~ age": ["age"],
    "Mo hinh 2: chol ~ bmi": ["bmi"],
    "Mo hinh 3: chol ~ age + bmi": ["age", "bmi"],
}


def load_health() -> pd.DataFrame:
    if "health" not in _CACHE:
        df = pd.read_csv(_need("health.csv"))
        miss = [c for c in ("age", "bmi", "chol") if c not in df.columns]
        if miss:
            raise ValueError(f"health.csv thieu cot: {miss}")
        _CACHE["health"] = df[["age", "bmi", "chol"]].dropna()
    return _CACHE["health"]


def train_models() -> dict:
    """Huan luyen 3 mo hinh (du lieu chi ~18 dong nen huan luyen nhanh, co cache)."""
    if "models" in _CACHE:
        return _CACHE["models"]
    df = load_health()
    y = df["chol"]
    models, rows = {}, []
    for name, feats in SPECS.items():
        X = df[feats]
        m = LinearRegression().fit(X, y)
        pred = m.predict(X)
        loo = cross_val_predict(LinearRegression(), X, y, cv=LeaveOneOut())
        models[name] = m
        rows.append({
            "model": name,
            "intercept": round(float(m.intercept_), 4),
            "coef": ", ".join(f"{f}={c:.4f}" for f, c in zip(feats, m.coef_)),
            "r2_train": round(float(r2_score(y, pred)), 4),
            "rmse_train": round(float(mean_squared_error(y, pred) ** 0.5), 4),
            "r2_loo": round(float(r2_score(y, loo)), 4),
            "rmse_loo": round(float(mean_squared_error(y, loo) ** 0.5), 4),
        })
    out = {
        "models": models, "results": rows,
        "train_range": {"age": (float(df.age.min()), float(df.age.max())),
                        "bmi": (float(df.bmi.min()), float(df.bmi.max()))},
        "n": int(len(df)),
    }
    _CACHE["models"] = out
    return out


def calc_bmi(height_cm: float, weight_kg: float) -> float:
    return weight_kg / (height_cm / 100.0) ** 2


def bmi_category(bmi: float) -> tuple[str, str]:
    if bmi < 18.5:
        return "Underweight (thieu can)", "Low"
    if bmi < 25:
        return "Normal (binh thuong)", "Average"
    if bmi < 30:
        return "Overweight (thua can)", "Mildly increased"
    if bmi < 35:
        return "Obese class I (beo phi do I)", "Moderate"
    if bmi < 40:
        return "Obese class II (beo phi do II)", "Severe"
    return "Obese class III (beo phi do III)", "Very Severe"


def predict_cholesterol(age: float, bmi: float) -> float:
    m = train_models()["models"]["Mo hinh 3: chol ~ age + bmi"]
    return float(m.predict(pd.DataFrame({"age": [age], "bmi": [bmi]}))[0])


def correlation_info() -> dict:
    df = load_health()
    corr = df.corr()
    pairs = []
    for a, b in [("age", "chol"), ("bmi", "chol"), ("age", "bmi")]:
        r, p = stats.pearsonr(df[a], df[b])
        pairs.append({"pair": f"{a} - {b}", "r": round(float(r), 3), "p": float(f"{p:.2g}")})
    return {"corr": corr.round(3).to_dict(), "pairs": pairs, "n": int(len(df))}


def fig_correlation() -> bytes:
    df = load_health()
    corr = df.corr()
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    im = axes[0].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels(corr.columns)
    axes[0].set_yticks(range(3)); axes[0].set_yticklabels(corr.columns)
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    axes[0].set_title("Ma tran tuong quan")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    for ax, (a, b) in zip(axes[1:], [("age", "chol"), ("bmi", "chol"), ("age", "bmi")]):
        ax.scatter(df[a], df[b])
        ax.set_xlabel(a); ax.set_ylabel(b); ax.set_title(f"{b} theo {a}")
        ax.grid(True, linestyle=":", alpha=0.6)
    return png(fig)


def fig_regression() -> bytes:
    df = load_health()
    y = df["chol"]
    t = train_models()
    models, res = t["models"], {r["model"]: r for r in t["results"]}
    fig = plt.figure(figsize=(18, 5))
    for k, (feat, name) in enumerate([("age", "Mo hinh 1: chol ~ age"),
                                      ("bmi", "Mo hinh 2: chol ~ bmi")]):
        ax = fig.add_subplot(1, 3, k + 1)
        ax.scatter(df[feat], y, label="Du lieu")
        xs = np.linspace(df[feat].min(), df[feat].max(), 100).reshape(-1, 1)
        ax.plot(xs, models[name].predict(pd.DataFrame(xs, columns=[feat])), "r-", label="Duong hoi quy")
        ax.set_title(f"{name}  (R^2 = {res[name]['r2_train']:.3f})")
        ax.set_xlabel(feat); ax.set_ylabel("chol")
        ax.grid(True, linestyle=":", alpha=0.6); ax.legend()
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax3.scatter(df.age, df.bmi, y, c="tab:blue", s=30)
    ga, gb = np.meshgrid(np.linspace(df.age.min(), df.age.max(), 20),
                         np.linspace(df.bmi.min(), df.bmi.max(), 20))
    grid = pd.DataFrame({"age": ga.ravel(), "bmi": gb.ravel()})
    ax3.plot_surface(ga, gb, models["Mo hinh 3: chol ~ age + bmi"].predict(grid).reshape(ga.shape),
                     alpha=0.3, color="red")
    ax3.set_xlabel("age"); ax3.set_ylabel("bmi"); ax3.set_zlabel("chol")
    return png(fig)


# ======================= BAI 4: GDP VA LAM PHAT (SEABORN) ======================
PERIODS = [(1996, 2003, "1996-2003"), (2004, 2007, "2004-2007"), (2008, 2011, "2008-2011"),
           (2012, 2019, "2012-2019"), (2020, 2024, "2020-2024")]


def inflation_level(v: float) -> str:
    if v < 0:
        return "Negative"
    if v < 5:
        return "Low"
    if v < 10:
        return "Moderate"
    return "High"


def load_macro() -> pd.DataFrame:
    if "macro" in _CACHE:
        return _CACHE["macro"]
    gdp = pd.read_csv(_need("vietnam_gdp_growth_1985_2024.csv")).rename(
        columns={"Nam": "Year", "Tang_truong_%": "GDP"})
    inf = pd.read_csv(_need("vietnam_inflation_1996_2024.csv")).rename(
        columns={"Nam": "Year", "Lam_phat_%": "Inflation"})
    df = gdp.merge(inf, on="Year", how="inner").sort_values("Year").reset_index(drop=True)
    df["Period"] = pd.cut(df["Year"], bins=[p[0] - 1 for p in PERIODS] + [PERIODS[-1][1]],
                          labels=[p[2] for p in PERIODS])
    df["Inflation level"] = df["Inflation"].map(inflation_level)
    _CACHE["macro"] = df
    return df


def macro_info() -> dict:
    df = load_macro()
    pr, pp = stats.pearsonr(df["Inflation"], df["GDP"])
    sr, sp = stats.spearmanr(df["Inflation"], df["GDP"])
    by = (df.groupby("Period", observed=True)
          .agg(GDP_mean=("GDP", "mean"), Inflation_mean=("Inflation", "mean"),
               Inflation_std=("Inflation", "std"), Years=("Year", "count")).round(2))
    return {
        "n": int(len(df)), "year_min": int(df.Year.min()), "year_max": int(df.Year.max()),
        "pearson": [round(float(pr), 3), float(f"{pp:.2g}")],
        "spearman": [round(float(sr), 3), float(f"{sp:.2g}")],
        "gdp_mean": round(float(df.GDP.mean()), 2),
        "inf_mean": round(float(df.Inflation.mean()), 2),
        "inf_max": {"year": int(df.loc[df.Inflation.idxmax(), "Year"]), "v": round(float(df.Inflation.max()), 2)},
        "gdp_min": {"year": int(df.loc[df.GDP.idxmin(), "Year"]), "v": round(float(df.GDP.min()), 2)},
        "by_period": [{"period": str(i), **{k: (None if pd.isna(v) else float(v)) for k, v in r.items()}}
                      for i, r in by.iterrows()],
    }


def macro_chart(name: str) -> bytes:
    sns.set_theme(style="whitegrid", font_scale=1.0)
    df = load_macro()
    if name == "duong":
        long = df.melt(id_vars="Year", value_vars=["GDP", "Inflation"],
                       var_name="Indicator", value_name="Value")
        long["Indicator"] = long["Indicator"].replace({"GDP": "GDP growth"})
        fig, ax = plt.subplots(figsize=(12, 5.5))
        sns.lineplot(data=long, x="Year", y="Value", hue="Indicator", style="Indicator",
                     markers=True, dashes=False, linewidth=2, ax=ax)
        ax.axhline(0, color="gray", lw=1)
        ax.set_ylim(min(-4, long.Value.min() - 1), max(26, long.Value.max() + 1))
        ax.set_title(f"GDP growth and inflation in Vietnam, {df.Year.min()}-{df.Year.max()}")
        ax.set_xlabel("Year"); ax.set_ylabel("Rate (%)")
    elif name == "cot":
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        sns.barplot(data=df, x="Year", y="Inflation", hue="Inflation level", dodge=False, ax=axes[0])
        axes[0].set_title("Annual inflation"); axes[0].set_ylabel("Inflation (%)")
        sns.barplot(data=df, x="Year", y="GDP", color="steelblue", ax=axes[1])
        axes[1].axhline(df.GDP.mean(), color="red", linestyle="--", label=f"Mean = {df.GDP.mean():.2f}%")
        axes[1].set_title("Annual GDP growth"); axes[1].set_ylabel("GDP growth (%)")
        axes[1].tick_params(axis="x", rotation=60); axes[1].legend()
    elif name == "phantan":
        r, _ = stats.pearsonr(df.Inflation, df.GDP)
        fig, ax = plt.subplots(figsize=(9.5, 6.5))
        sns.regplot(data=df, x="Inflation", y="GDP", scatter=False, color="gray", ax=ax)
        sns.scatterplot(data=df, x="Inflation", y="GDP", hue="Period", s=90, ax=ax)
        ax.set_title(f"Inflation and GDP growth (r={r:.2f})")
        ax.set_xlabel("Inflation (%)"); ax.set_ylabel("GDP growth (%)")
    elif name == "giaidoan":
        by = (df.groupby("Period", observed=True)
              .agg(GDP_mean=("GDP", "mean"), Inflation_mean=("Inflation", "mean")).round(2))
        pdata = by.reset_index().melt(id_vars="Period", value_vars=["GDP_mean", "Inflation_mean"],
                                      var_name="Indicator", value_name="Mean")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.barplot(data=pdata, x="Period", y="Mean", hue="Indicator", ax=axes[0])
        sns.boxplot(data=df, x="Period", y="Inflation", ax=axes[1])
        sns.stripplot(data=df, x="Period", y="Inflation", color="black", size=4, ax=axes[1])
    elif name == "tuongquan":
        lag = df[["GDP", "Inflation"]].copy()
        lag["Inflation_lag1"] = lag["Inflation"].shift(1)
        lag["GDP_lag1"] = lag["GDP"].shift(1)
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(lag.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                    square=True, ax=ax)
        ax.set_title("Correlation matrix with one-year lag")
    else:
        raise KeyError(name)
    return png(fig)
