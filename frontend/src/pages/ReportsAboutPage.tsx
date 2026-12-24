import React, { useEffect, useState } from 'react'
import { Download, FileArchive, FileSpreadsheet, FileText, Trash2 } from 'lucide-react'
import { Spinner, fmtNum } from '../components/Ui'
import { useJob } from '../hooks/useJob'
import { api, csvUrl } from '../services/api'

const CSV_DOCS: Record<string, string> = {
  'feature_stability_scores.csv':
    'Per-feature FSS (0–100), direction consistency, mean/min/max effect sizes, per-dataset AUCs & directions, domain sensitivity, shortcut flags, and STABLE/SHORTCUT verdict.',
  'cross_dataset_results.csv':
    'Every model × train→test pair × baseline/de-biased/weighted evaluation row with accuracy, ROC-AUC, F1, precision, recall, confusion matrix (TN/FP/FN/TP), and 95% bootstrap CIs.',
  'shortcut_flip_attack.csv':
    'Controlled evasion comparison per train→test pair, model, attack mode (fixed/adaptive), and k flipped features: baseline evasion, de-biased evasion, and evasion drop.',
  'mcnemar_results.csv':
    "Paired McNemar's statistical significance tests comparing baseline vs. de-biased predictions on identical overlap-free test sets.",
}

export function ReportsAboutPage() {
  const { version } = useJob()
  const [reports, setReports] = useState<any>(null)
  const [exps, setExps] = useState<any[]>([])
  const [loading, setLoading] = useState(true)

  const load = () => {
    setLoading(true)
    Promise.all([
      api.reportsList().catch(() => null),
      api.experiments().then((r) => r.experiments || []).catch(() => []),
    ]).then(([rep, ex]) => {
      setReports(rep)
      setExps(ex)
      setLoading(false)
    })
  }

  useEffect(load, [version])

  const delExp = async (id: string) => {
    if (!window.confirm(`Delete experiment ${id}?`)) return
    await api.deleteExperiment(id)
    load()
  }

  if (loading) return <Spinner label="Loading reports & experiment history..." />

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold">Reports, Experiment History &amp; About VerifyURL</h2>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Export real experimental outputs as CSV, Excel, ZIP, or PDF, review experiment runs, and read the full project methodology.
        </p>
      </div>

      {/* Downloads Section */}
      <div className="card p-6">
        <h3 className="text-sm font-semibold">Downloadable Research Artifacts</h3>
        <div className="mt-4 flex flex-wrap gap-3">
          <a href="/api/reports/pdf" className="btn-primary">
            <FileText className="h-4 w-4" /> Download Full PDF Report
          </a>
          <a href="/api/reports/excel" className="btn-secondary">
            <FileSpreadsheet className="h-4 w-4 text-emerald-500" /> Download Excel Workbook (.xlsx)
          </a>
          <a href="/api/reports/bundle.zip" className="btn-secondary">
            <FileArchive className="h-4 w-4 text-cyan-500" /> Download All CSVs &amp; JSONs (.zip)
          </a>
        </div>

        <div className="mt-5 grid gap-3 sm:grid-cols-2">
          {(reports?.csvs || []).map((c: any) => (
            <div
              key={c.name}
              className="flex items-start justify-between gap-3 rounded-xl border border-slate-200 p-4 dark:border-slate-800"
            >
              <div className="min-w-0">
                <p className="font-mono text-xs font-bold text-indigo-500">{c.name}</p>
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{CSV_DOCS[c.name]}</p>
                <p className="mt-1.5 font-mono text-[11px] text-slate-400">
                  {c.exists ? `${(c.size_bytes / 1024).toFixed(1)} KB` : 'Not generated yet'}
                </p>
              </div>
              {c.exists && (
                <a href={csvUrl(c.name)} className="btn-secondary shrink-0 px-2.5 py-1.5 text-xs">
                  <Download className="h-3.5 w-3.5" />
                </a>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Experiment History */}
      <div className="card overflow-hidden">
        <div className="card-header">
          <h3 className="text-sm font-semibold">Experiment History ({exps.length} runs saved in DB)</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900/60">
              <tr>
                <th className="px-4 py-3">ID</th>
                <th className="px-4 py-3">Name</th>
                <th className="px-3 py-3">Type</th>
                <th className="px-3 py-3">Seed</th>
                <th className="px-3 py-3">Duration</th>
                <th className="px-3 py-3">Status</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {exps.map((e) => (
                <tr key={e.id}>
                  <td className="px-4 py-2.5 font-mono">{e.id}</td>
                  <td className="px-4 py-2.5 font-medium">{e.name}</td>
                  <td className="px-3 py-2.5 capitalize">{e.kind}</td>
                  <td className="px-3 py-2.5 font-mono">{e.random_seed}</td>
                  <td className="px-3 py-2.5 font-mono">{e.duration_seconds ? `${e.duration_seconds}s` : '—'}</td>
                  <td className="px-3 py-2.5">
                    <span className={e.status === 'completed' ? 'badge-stable' : 'badge-shortcut'}>{e.status}</span>
                  </td>
                  <td className="px-4 py-2.5 text-right">
                    <button onClick={() => delExp(e.id)} className="text-slate-400 hover:text-rose-500" title="Delete">
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </td>
                </tr>
              ))}
              {exps.length === 0 && (
                <tr>
                  <td colSpan={7} className="px-4 py-6 text-center text-slate-500">
                    No experiments saved yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* About / Academic Summary */}
      <div className="card space-y-5 p-6 text-sm leading-relaxed">
        <div className="border-b border-slate-200 pb-4 dark:border-slate-800">
          <p className="text-xs font-semibold uppercase tracking-wider text-indigo-500">Final-Year Research Project</p>
          <h3 className="mt-1 text-xl font-bold">
            VerifyURL: Feature-Stability-Aware Cross-Dataset Evaluation of URL-Based Phishing Classifiers
          </h3>
          <div className="mt-2 flex flex-wrap gap-x-6 gap-y-1 text-xs text-slate-500 dark:text-slate-400">
            <span>
              <strong>Authors:</strong> M. Zohaib (FA23-BSE-048) &amp; Abdul Rehman (FA23-BSE-021)
            </span>
            <span>
              <strong>Supervisor:</strong> [Supervisor Name — Placeholder]
            </span>
          </div>
        </div>

        <div>
          <h4 className="font-bold">Problem Statement</h4>
          <p className="mt-1.5 text-slate-600 dark:text-slate-300">
            Machine-learning phishing URL detectors frequently report 95–99% accuracy on single-dataset benchmarks, yet
            degrade sharply when deployed against unseen real-world phishing campaigns. A root cause is{' '}
            <strong>shortcut learning</strong>: classifiers latch onto dataset-specific collection artefacts (such as
            HTTPS prevalence, leading <code>www.</code> patterns, subdomain depth, or domain overrepresentation) whose
            statistical relationship with phishing reverses or disappears across independent crawls.
          </p>
          <p className="mt-2 text-slate-600 dark:text-slate-300">
            DBPD addresses this failure mode purely from URL-lexical and structural features (without external web
            fetches, HTML scraping, or screenshots). By introducing a mathematically defined{' '}
            <strong>Feature Stability Score (FSS)</strong>, DBPD identifies features that preserve predictive direction
            and effect size across independent datasets (PhiUSIIL, URL-Phish, and PhishOFE), removes or down-weights
            unstable shortcut features, evaluates honestly across all 6 unseen dataset transfer pairs using 5 classifier
            families, and quantifies adversarial resilience through a controlled shortcut-flip attack.
          </p>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <div className="rounded-xl bg-slate-100/70 p-4 text-xs dark:bg-slate-800/50">
            <h4 className="text-sm font-bold">Methodology Summary</h4>
            <ul className="mt-2 list-disc space-y-1.5 pl-4 text-slate-600 dark:text-slate-300">
              <li>
                <strong>Consistent URL Feature Extractor:</strong> 39 offline lexical, domain, and statistical features
                computed identically across PhiUSIIL, URL-Phish, and PhishOFE (with PhiUSIIL's raw labels inverted so 1 =
                phishing everywhere).
              </li>
              <li>
                <strong>Feature Stability Score (FSS):</strong> Combines Direction Consistency, Effect-Size Stability,
                and Temporal Stability (when timestamps exist) with available-component normalization.
              </li>
              <li>
                <strong>5 Classifier Families:</strong> Logistic Regression (StandardScaler), Random Forest (300 trees),
                LightGBM (300), XGBoost (300), and MLP (64→32) with leave-target-out FSS and strict exact-URL overlap
                removal.
              </li>
              <li>
                <strong>Shortcut-Flip Robustness &amp; SHAP:</strong> Flips 3–5 attacker-controllable features to
                benign training medians (with ratio consistency) and compares global/local SHAP attributions.
              </li>
            </ul>
          </div>

          <div className="rounded-xl bg-slate-100/70 p-4 text-xs dark:bg-slate-800/50">
            <h4 className="text-sm font-bold">Honest Research Limitations</h4>
            <ul className="mt-2 list-disc space-y-1.5 pl-4 text-slate-600 dark:text-slate-300">
              <li>
                <strong>No Collection Timestamps:</strong> Public PhiUSIIL, URL-Phish, and PhishOFE releases lack
                reliable timestamps, so temporal drift evaluation is marked unavailable rather than simulated.
              </li>
              <li>
                <strong>Feature-Space Attack:</strong> The shortcut-flip test manipulates feature vectors with ratio
                recomputation; not every feature combination is guaranteed to correspond to a live deployable URL.
              </li>
              <li>
                <strong>Lexical Scope Only:</strong> URL strings alone cannot detect compromised legitimate websites
                hosting phishing pages without content/network telemetry.
              </li>
              <li>
                <strong>Experimental Thresholds:</strong> Default FSS weights and the 30th-percentile shortcut cutoff
                are experimental research choices, not universal standards.
              </li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  )
}
