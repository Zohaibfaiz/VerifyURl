"""Result figures + downloadable reports (CSV zip / Excel / PDF).  Everything is read from real outputs."""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from ..core.config import OUTPUT_DIR, PLOTS_DIR, REPORTS_DIR

sns.set_theme(style="whitegrid")
C_BASE, C_DEB = "#f43f5e", "#22c55e"


def make_result_figures(cdf: pd.DataFrame, adf: pd.DataFrame, fss: pd.DataFrame, plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    # ---- FSS bars
    top = fss.nlargest(15, "fss")
    bot = fss.nsmallest(15, "fss")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].barh(top["feature"][::-1], top["fss"][::-1], color="#22c55e")
    axes[0].set_title("Top 15 features by FSS")
    axes[1].barh(bot["feature"][::-1], bot["fss"][::-1], color="#f43f5e")
    axes[1].set_title("Bottom 15 features by FSS")
    for a in axes:
        a.set_xlabel("FSS (0-100)")
    fig.tight_layout(); fig.savefig(plot_dir / "fss_bars.png", dpi=130); plt.close(fig)

    if len(cdf):
        cross = cdf[cdf.scenario == "cross_dataset"]
        # ---- accuracy heatmaps (mean over models) baseline / debiased
        keys = sorted(set(cdf.train))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, tag in zip(axes, ("baseline", "debiased")):
            sub = cdf[cdf.tag == tag]
            mat = sub.groupby(["train", "test"]).accuracy.mean().unstack().reindex(index=keys, columns=keys)
            sns.heatmap(mat * 100, annot=True, fmt=".1f", cmap="RdYlGn", vmin=40, vmax=100, ax=ax, cbar=False)
            ax.set_title(f"{tag}: mean accuracy % (diagonal = in-distribution)")
            ax.set_ylabel("train"); ax.set_xlabel("test")
        fig.tight_layout(); fig.savefig(plot_dir / "accuracy_heatmap.png", dpi=130); plt.close(fig)

        # ---- model comparison
        g = cross.groupby(["model_name", "tag"])[["accuracy", "f1", "roc_auc"]].mean().reset_index()
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for ax, metric in zip(axes, ("accuracy", "f1", "roc_auc")):
            sns.barplot(data=g, x="model_name", y=metric, hue="tag", ax=ax,
                        palette={"baseline": C_BASE, "debiased": C_DEB, "weighted": "#6366f1"})
            ax.set_title(f"Cross-dataset mean {metric}"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=25)
            ax.set_ylim(0, 1)
        fig.tight_layout(); fig.savefig(plot_dir / "model_comparison.png", dpi=130); plt.close(fig)

        # ---- in-distribution vs cross
        base = cdf[cdf.tag == "baseline"].groupby(["model_name", "scenario"]).accuracy.mean().reset_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=base, x="model_name", y="accuracy", hue="scenario", ax=ax,
                    palette={"in_distribution": "#38bdf8", "cross_dataset": "#f97316"})
        ax.set_ylim(0, 1); ax.set_title("Baseline accuracy: in-distribution vs cross-dataset"); ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout(); fig.savefig(plot_dir / "indist_vs_cross.png", dpi=130); plt.close(fig)

    if len(adf):
        for mode in adf.attack_mode.unique():
            sub = adf[(adf.attack_mode == mode)]
            sub = sub[sub.model == "rf"] if (sub.model == "rf").any() else sub
            sub = sub.assign(pair=sub.train + "→" + sub.test)
            ks = sorted(sub.k.unique())
            fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), squeeze=False)
            for ax, k in zip(axes[0], ks):
                s = sub[sub.k == k]
                x = np.arange(len(s)); w = 0.38
                ax.bar(x - w / 2, s.baseline_evasion * 100, w, label="baseline", color=C_BASE)
                ax.bar(x + w / 2, s.debiased_evasion * 100, w, label="de-biased", color=C_DEB)
                ax.set_xticks(x); ax.set_xticklabels(s.pair, rotation=35, ha="right", fontsize=8)
                ax.set_ylim(0, 100); ax.set_title(f"{mode} attack · flip {k} features"); ax.set_ylabel("evasion %")
            axes[0][0].legend()
            fig.tight_layout(); fig.savefig(plot_dir / f"evasion_{mode}.png", dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------
# Excel / CSV bundle / PDF
# ----------------------------------------------------------------------------
CSV_FILES = ["feature_stability_scores.csv", "cross_dataset_results.csv", "shortcut_flip_attack.csv",
             "mcnemar_results.csv"]


def _read(name: str) -> pd.DataFrame | None:
    p = OUTPUT_DIR / name
    return pd.read_csv(p) if p.exists() else None


def build_excel() -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for n in CSV_FILES:
            df = _read(n)
            if df is not None:
                df.to_excel(xw, sheet_name=n.replace(".csv", "")[:31], index=False)
        s = OUTPUT_DIR / "summary.json"
        if s.exists():
            js = json.loads(s.read_text(encoding="utf-8"))
            pd.json_normalize(js, sep=".").T.reset_index().rename(columns={"index": "key", 0: "value"}) \
                .astype(str).to_excel(xw, sheet_name="summary", index=False)
    return buf.getvalue()


def build_csv_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in CSV_FILES + ["summary.json", "debias_plans.json", "leakage_control.json", "dataset_quality.json"]:
            p = OUTPUT_DIR / n
            if p.exists():
                zf.write(p, n)
    return buf.getvalue()


def _text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.95, title, fontsize=16, weight="bold", va="top")
    y = 0.90
    for ln in lines:
        fig.text(0.07, y, ln, fontsize=8.5, va="top", family="monospace" if ln.startswith("  ") else None,
                 wrap=True)
        y -= 0.022 * (1 + ln.count("\n"))
        if y < 0.05:
            break
    pdf.savefig(fig); plt.close(fig)


def build_pdf() -> bytes:
    buf = io.BytesIO()
    summ = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8")) if (OUTPUT_DIR / "summary.json").exists() else {}
    with PdfPages(buf) as pdf:
        h = summ.get("headline", {})
        lines = [f"Generated: {datetime.now():%Y-%m-%d %H:%M}   Run: {summ.get('run_id', 'n/a')}",
                 f"Datasets: {', '.join(summ.get('datasets', {}).values())}", "",
                 "METHODOLOGY",
                 "  FSS = 100 x (w_d*Direction + w_e*EffectStability + w_t*Temporal) / sum(available weights)",
                 "  Direction = fraction of informative datasets agreeing with the majority AUC direction.",
                 "  EffectStability = mean(|2*AUC-1|) x min/max effect across datasets (rescaled to 0-1).",
                 "  Temporal stability is reported only when reliable timestamps exist.",
                 "  Verdict SHORTCUT: direction consistency < 1 OR FSS <= 30th percentile (experimental choices).",
                 "  De-biased model = trained on STABLE features only (leave-target-out FSS by default).",
                 "  Leakage control: exact URL overlaps removed from the test side; scalers fitted on train only.",
                 "", "HEADLINE (real computed values)"]
        for k, v in h.items():
            lines.append(f"  {k}: {v:.4f}" if isinstance(v, (int, float)) and v is not None else f"  {k}: {v}")
        for mode, d in summ.get("attack_headline", {}).items():
            for k, r in d.items():
                lines.append(f"  {mode} attack, flip {k}: evasion baseline {100*r['baseline_evasion']:.1f}% -> "
                             f"de-biased {100*r['debiased_evasion']:.1f}%")
        for w in summ.get("warnings", []):
            lines.append(f"  WARNING: {w}")
        _text_page(pdf, "VerifyURL — De-Biased Phishing URL Detection Report", lines)
        for img in ("class_balance", "fss_bars", "accuracy_heatmap", "model_comparison", "indist_vs_cross",
                    "evasion_fixed", "evasion_adaptive", "shap_summary", "shap_summary_debiased",
                    "correlation_heatmap", "scaling_effect"):
            p = PLOTS_DIR / f"{img}.png"
            if p.exists():
                fig = plt.figure(figsize=(11.69, 8.27))
                ax = fig.add_axes([0.02, 0.02, 0.96, 0.92]); ax.axis("off")
                ax.imshow(plt.imread(p)); ax.set_title(img.replace("_", " "), fontsize=12)
                pdf.savefig(fig); plt.close(fig)
        fss = _read("feature_stability_scores.csv")
        if fss is not None:
            rows = ["  rank feature                     FSS   dirCons meanEff verdict"]
            for _, r in fss.head(45).iterrows():
                rows.append(f"  {int(r['rank']):>4} {r['feature']:<26}{r['fss']:>6.1f} {r['direction_consistency']:>7.2f} "
                            f"{r['mean_effect']:>7.3f} {r['verdict']}")
            _text_page(pdf, "Feature Stability Scores", rows)
    return buf.getvalue()
