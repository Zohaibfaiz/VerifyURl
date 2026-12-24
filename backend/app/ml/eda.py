"""Exploratory data analysis: statistics (JSON for interactive charts) + static PNG figures.

Everything is computed from the prepared (cleaned + featurised) datasets.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

from ..core.config import RANDOM_STATE
from .feature_extraction import FEATURE_NAMES

log = logging.getLogger(__name__)
HIST_FEATURES = ["URLLength", "NoOfDotsInURL", "URLEntropy", "DegitRatioInURL", "SpacialCharRatioInURL",
                 "NoOfSubDomain"]
PALETTE = {0: "#38bdf8", 1: "#f43f5e"}          # benign = sky, phishing = rose
sns.set_theme(style="whitegrid", context="notebook")


def _hist(frames: dict[str, pd.DataFrame], feat: str, bins: int = 30) -> dict:
    pooled = np.concatenate([f[feat].to_numpy() for f in frames.values()])
    hi = float(np.percentile(pooled, 99)) or 1.0
    lo = float(pooled.min())
    edges = np.linspace(lo, hi, bins + 1)
    out = {"feature": feat, "edges": edges.round(4).tolist(), "datasets": {}}
    for k, f in frames.items():
        d = {}
        for lab, name in ((0, "benign"), (1, "phishing")):
            v = np.clip(f.loc[f["label"] == lab, feat].to_numpy(), lo, hi)
            h, _ = np.histogram(v, bins=edges)
            d[name] = (h / max(h.sum(), 1)).round(5).tolist()      # density per class
        out["datasets"][k] = d
    return out


def run_eda(frames: dict[str, pd.DataFrame], names: dict[str, str], plot_dir: Path,
            seed: int = RANDOM_STATE) -> dict:
    plot_dir.mkdir(parents=True, exist_ok=True)
    keys = list(frames)
    feats = [f for f in FEATURE_NAMES if f in frames[keys[0]].columns]
    rng_samples = {k: f.sample(min(len(f), 20000), random_state=seed) for k, f in frames.items()}
    pooled = pd.concat([s.assign(_ds=names[k]) for k, s in rng_samples.items()], ignore_index=True)

    # ---------------- JSON statistics ----------------
    class_counts = [{"dataset": names[k], "benign": int((f["label"] == 0).sum()),
                     "phishing": int((f["label"] == 1).sum())} for k, f in frames.items()]
    hists = [_hist(frames, h) for h in HIST_FEATURES if h in feats]

    means = []
    for k, f in frames.items():
        for lab, nm in ((0, "benign"), (1, "phishing")):
            row = {"dataset": names[k], "class": nm}
            row.update({c: float(f.loc[f["label"] == lab, c].mean()) for c in feats})
            means.append(row)

    desc = []
    for c in feats:
        v = pooled[c]
        q1, q3 = v.quantile(.25), v.quantile(.75)
        iqr = q3 - q1
        desc.append({"feature": c, "mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
                     "median": float(v.median()), "max": float(v.max()), "skew": float(v.skew()),
                     "outlier_pct": float(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).mean() * 100)
                     if iqr > 0 else 0.0})

    # scaling demo: fit StandardScaler on the FIRST dataset, apply to all => exposes dataset shift
    ref = keys[0]
    sc = StandardScaler().fit(frames[ref][feats])
    shift = []
    for k in keys:
        z = sc.transform(rng_samples[k][feats])
        shift.append({"dataset": names[k], **{c: float(z[:, j].mean()) for j, c in enumerate(feats)}})

    corr = pooled[feats].corr(method="spearman").fillna(0)
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((cols[i], cols[j], float(corr.iloc[i, j])))
    pairs.sort(key=lambda t: -abs(t[2]))

    tld = []
    for k, f in frames.items():
        top = f["tld"].value_counts().head(8)
        for t, n in top.items():
            sub = f[f["tld"] == t]
            tld.append({"dataset": names[k], "tld": t or "(none)", "count": int(n),
                        "phishing_rate": float(sub["label"].mean())})

    stats = {
        "class_counts": class_counts, "histograms": hists, "feature_means": means, "describe": desc,
        "scaling_reference": names[ref], "scaled_mean_by_dataset": shift,
        "correlation": {"features": cols, "matrix": corr.round(3).values.tolist()},
        "top_correlated_pairs": [{"a": a, "b": b, "rho": r} for a, b, r in pairs[:12]],
        "top_tlds": tld,
        "n_features": len(feats),
    }

    # ---------------- PNG figures ----------------
    figs = {}
    # 1 class balance
    fig, ax = plt.subplots(figsize=(7, 4))
    cdf = pd.DataFrame(class_counts).set_index("dataset")
    cdf.plot(kind="bar", stacked=True, color=[PALETTE[0], PALETTE[1]], ax=ax, rot=0)
    ax.set_title("Class balance per dataset (1 = phishing)")
    ax.set_ylabel("URLs")
    fig.tight_layout(); fig.savefig(plot_dir / "class_balance.png", dpi=130); plt.close(fig)
    figs["class_balance"] = "class_balance.png"

    # 2 feature distributions per dataset
    fig, axes = plt.subplots(len(keys), len(HIST_FEATURES[:4]), figsize=(14, 2.8 * len(keys)), squeeze=False)
    for i, k in enumerate(keys):
        for j, h in enumerate(HIST_FEATURES[:4]):
            hi = np.percentile(pooled[h], 99)
            for lab in (0, 1):
                v = frames[k].loc[frames[k]["label"] == lab, h].clip(upper=hi)
                axes[i][j].hist(v, bins=30, alpha=.55, density=True, color=PALETTE[lab],
                                label="phishing" if lab else "benign")
            axes[i][j].set_title(f"{names[k]} · {h}", fontsize=9)
            axes[i][j].tick_params(labelsize=7)
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Feature distributions by class (clipped at 99th percentile)")
    fig.tight_layout(); fig.savefig(plot_dir / "feature_distributions.png", dpi=120); plt.close(fig)
    figs["feature_distributions"] = "feature_distributions.png"

    # 3 correlation heatmap
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax, square=True,
                xticklabels=True, yticklabels=True, cbar_kws={"shrink": .7})
    ax.tick_params(labelsize=7)
    ax.set_title("Spearman correlation between URL features (pooled sample)")
    fig.tight_layout(); fig.savefig(plot_dir / "correlation_heatmap.png", dpi=120); plt.close(fig)
    figs["correlation_heatmap"] = "correlation_heatmap.png"

    # 4 scaling effect (boxplots raw vs standardised)
    show = [c for c in HIST_FEATURES if c in feats][:5]
    fig, axes = plt.subplots(2, len(show), figsize=(3 * len(show), 6))
    scz = StandardScaler().fit(pooled[show])
    z = pd.DataFrame(scz.transform(pooled[show]), columns=show)
    for j, c in enumerate(show):
        sns.boxplot(data=pooled, x="_ds", y=c, ax=axes[0][j], showfliers=False, hue="_ds", legend=False)
        axes[0][j].set_title(f"raw · {c}", fontsize=9); axes[0][j].set_xlabel("")
        axes[0][j].tick_params(labelsize=7)
        zz = z[[c]].assign(_ds=pooled["_ds"])
        sns.boxplot(data=zz, x="_ds", y=c, ax=axes[1][j], showfliers=False, hue="_ds", legend=False)
        axes[1][j].set_title(f"standardised · {c}", fontsize=9); axes[1][j].set_xlabel("")
        axes[1][j].tick_params(labelsize=7)
    fig.suptitle("Effect of StandardScaler (used for Logistic Regression & MLP; trees are scale-invariant)")
    fig.tight_layout(); fig.savefig(plot_dir / "scaling_effect.png", dpi=120); plt.close(fig)
    figs["scaling_effect"] = "scaling_effect.png"

    # 5 dataset shift heatmap
    sh = pd.DataFrame(shift).set_index("dataset")
    fig, ax = plt.subplots(figsize=(14, 2.4 + 0.5 * len(keys)))
    sns.heatmap(sh.clip(-3, 3), cmap="coolwarm", center=0, annot=False, ax=ax, xticklabels=True)
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.set_title(f"Dataset shift: mean of standardised features (scaler fitted on {names[ref]})")
    fig.tight_layout(); fig.savefig(plot_dir / "dataset_shift.png", dpi=120); plt.close(fig)
    figs["dataset_shift"] = "dataset_shift.png"

    stats["figures"] = figs
    return stats
