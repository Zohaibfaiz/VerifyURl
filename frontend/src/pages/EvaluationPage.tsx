import React, { useEffect, useMemo, useState } from 'react'
import { Clock, Cpu, Download, Play, ShieldCheck } from 'lucide-react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Banner, EmptyState, Spinner, fmtNum, fmtPct } from '../components/Ui'
import { useJob } from '../hooks/useJob'
import { api, csvUrl } from '../services/api'
import { CrossDatasetRow } from '../types/dbpd'

type MetricKey = 'accuracy' | 'roc_auc' | 'f1' | 'precision' | 'recall' | 'balanced_accuracy'

const METRICS: { key: MetricKey; label: string }[] = [
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'roc_auc', label: 'ROC-AUC' },
  { key: 'f1', label: 'F1-Score' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'balanced_accuracy', label: 'Balanced Acc' },
]

export function EvaluationPage() {
  const { running, version, watchJob } = useJob()
  const [data, setData] = useState<any>(null)
  const [temporal, setTemporal] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [metric, setMetric] = useState<MetricKey>('accuracy')
  const [curveModel, setCurveModel] = useState('rf')
  const [curvePair, setCurvePair] = useState('')
  const [curves, setCurves] = useState<any>(null)
  const [selectedCm, setSelectedCm] = useState<CrossDatasetRow | null>(null)

  // Quick train state
  const [qtModel, setQtModel] = useState('rf')
  const [qtDataset, setQtDataset] = useState('phiusiil')
  const [qtMode, setQtMode] = useState<'baseline' | 'debiased'>('debiased')
  const [qtTrees, setQtTrees] = useState(300)
  const [qtMsg, setQtMsg] = useState<string | null>(null)

  useEffect(() => {
    setLoading(true)
    Promise.all([
      api.crossDataset().catch(() => null),
      api.temporal().catch(() => null),
    ]).then(([c, t]) => {
      setData(c)
      setTemporal(t)
      if (c?.rows?.length) {
        const firstCross = c.rows.find((r: CrossDatasetRow) => r.scenario === 'cross_dataset')
        if (firstCross) setCurvePair(`${firstCross.train}|${firstCross.test}`)
      }
      setLoading(false)
    })
  }, [version])

  useEffect(() => {
    if (!curvePair) return
    const [tr, te] = curvePair.split('|')
    api
      .curves(curveModel, tr, te)
      .then(setCurves)
      .catch(() => setCurves(null))
  }, [curveModel, curvePair, version])

  const dsNames: Record<string, string> = data?.datasets || {}
  const dsKeys = Object.keys(dsNames)
  const models: { key: string; name: string }[] = useMemo(() => {
    const map = new Map<string, string>()
    for (const r of data?.rows || []) map.set(r.model, r.model_name)
    return Array.from(map.entries()).map(([key, name]) => ({ key, name }))
  }, [data])

  const pairs = useMemo(() => {
    const out: { train: string; test: string; scenario: string }[] = []
    for (const tr of dsKeys) {
      out.push({ train: tr, test: tr, scenario: 'in_distribution' })
      for (const te of dsKeys) {
        if (tr !== te) out.push({ train: tr, test: te, scenario: 'cross_dataset' })
      }
    }
    return out
  }, [dsKeys])

  const lookup = (tag: string, train: string, test: string, model: string): CrossDatasetRow | undefined =>
    (data?.rows || []).find(
      (r: CrossDatasetRow) => r.tag === tag && r.train === train && r.test === test && r.model === model
    )

  const matrixMean = (tag: string, train: string, test: string): number | null => {
    const sub = (data?.rows || []).filter(
      (r: CrossDatasetRow) => r.tag === tag && r.train === train && r.test === test
    )
    if (!sub.length) return null
    const vals = sub.map((r: any) => r[metric]).filter((v: any) => v !== null && v !== undefined)
    return vals.length ? vals.reduce((a: number, b: number) => a + b, 0) / vals.length : null
  }

  const heatColor = (v: number | null) => {
    if (v === null) return 'bg-slate-800 text-slate-400'
    if (v >= 0.9) return 'bg-emerald-600/85 text-white'
    if (v >= 0.78) return 'bg-emerald-500/50 text-emerald-950 dark:text-white'
    if (v >= 0.65) return 'bg-amber-500/45 text-amber-950 dark:text-white'
    return 'bg-rose-500/60 text-white'
  }

  const rocData = useMemo(() => {
    const b = curves?.baseline?.roc || []
    const d = curves?.debiased?.roc || []
    const n = Math.max(b.length, d.length)
    return Array.from({ length: n }, (_, i) => ({
      fpr: b[i]?.[0] ?? d[i]?.[0] ?? 0,
      Baseline: b[i]?.[1],
      'De-Biased': d[i]?.[1],
    }))
  }, [curves])

  const runQuickTrain = async () => {
    setQtMsg(null)
    try {
      const params =
        qtModel === 'rf' || qtModel === 'lgbm' || qtModel === 'xgb'
          ? { n_estimators: qtTrees }
          : qtModel === 'logreg'
            ? { max_iter: 2000 }
            : { max_iter: 300 }
      const r = await api.quickTrain({
        model: qtModel,
        train_dataset: qtDataset,
        mode: qtMode,
        hyperparameters: params,
      })
      watchJob(r.job_id)
      setQtMsg(`Started custom training job ${r.job_id}. Watch sidebar progress.`)
    } catch (e: any) {
      setQtMsg(`Error: ${e.message}`)
    }
  }

  if (loading) return <Spinner label="Loading cross-dataset evaluation..." />
  if (!data)
    return (
      <EmptyState
        title="No Cross-Dataset Results Yet"
        description="Run the DBPD pipeline from the Dashboard to train all 5 classifiers across all 6 cross-dataset pairs."
      />
    )

  const hl = data.headline

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold">Cross-Dataset Evaluation &amp; 5 Classifiers</h2>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            All 6 directed dataset transfers + in-distribution 80/20 reference, bootstrap CIs, McNemar significance, and leakage control.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {METRICS.map((m) => (
            <button
              key={m.key}
              onClick={() => setMetric(m.key)}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                metric === m.key
                  ? 'bg-indigo-600 text-white'
                  : 'border border-slate-300 text-slate-600 dark:border-slate-700 dark:text-slate-300'
              }`}
            >
              {m.label}
            </button>
          ))}
          <a href={csvUrl('cross_dataset_results.csv')} className="btn-secondary text-xs">
            <Download className="h-3.5 w-3.5" /> CSV
          </a>
        </div>
      </div>

      {/* Accuracy Drop Insight Callout */}
      {hl && (
        <Banner tone="warning" title="Key Finding — In-Distribution vs. Cross-Dataset Generalization Gap">
          Baseline models achieve <strong>{fmtPct(hl.in_distribution_accuracy_baseline)}</strong> mean accuracy on
          in-distribution held-out splits, but drop to{' '}
          <strong>{fmtPct(hl.cross_dataset_accuracy_baseline)}</strong> on unseen datasets (a{' '}
          <strong>{(hl.accuracy_drop * 100).toFixed(1)} pp</strong> drop). De-biased models achieve{' '}
          <strong>{fmtPct(hl.cross_dataset_accuracy_debiased)}</strong> accuracy and{' '}
          <strong>{fmtPct(hl.cross_dataset_auc_debiased)}</strong> ROC-AUC cross-dataset (vs{' '}
          {fmtPct(hl.cross_dataset_auc_baseline)} baseline ROC-AUC).
        </Banner>
      )}

      {/* Heatmaps: Baseline vs De-Biased */}
      <div className="grid gap-6 lg:grid-cols-2">
        {(['baseline', 'debiased'] as const).map((tag) => (
          <div key={tag} className="card p-5">
            <h3 className="text-sm font-semibold capitalize">
              {tag === 'baseline' ? 'Baseline (All Features)' : 'De-Biased (Stable Features Only)'} — Train → Test Matrix (
              {METRICS.find((m) => m.key === metric)?.label})
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">Diagonal = In-distribution reference · Off-diagonal = Unseen dataset</p>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full border-separate border-spacing-1.5 text-center text-xs">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-slate-500">Train \ Test</th>
                    {dsKeys.map((k) => (
                      <th key={k} className="p-2 font-semibold">
                        {dsNames[k]}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {dsKeys.map((tr) => (
                    <tr key={tr}>
                      <td className="p-2 text-left font-semibold">{dsNames[tr]}</td>
                      {dsKeys.map((te) => {
                        const v = matrixMean(tag, tr, te)
                        return (
                          <td
                            key={te}
                            className={`rounded-lg p-3 font-mono font-bold ${heatColor(v)} ${
                              tr === te ? 'ring-2 ring-cyan-400/70' : ''
                            }`}
                          >
                            {fmtPct(v)}
                            {tr === te && <span className="block text-[10px] font-normal opacity-80">in-dist</span>}
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ))}
      </div>

      {/* Grouped Tables: Baseline & De-Biased */}
      {(['baseline', 'debiased'] as const).map((tag) => (
        <div key={tag} className="card overflow-hidden">
          <div className="card-header flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold">
                {tag === 'baseline'
                  ? 'Baseline Models (All Common URL Features)'
                  : 'De-Biased Models (STABLE Features Only — Leave-Target-Out FSS)'}
              </h3>
              <p className="text-xs text-slate-500">Click any score cell to inspect Confusion Matrix &amp; 95% Bootstrap CI</p>
            </div>
            <span className={tag === 'baseline' ? 'badge-shortcut' : 'badge-stable'}>
              {tag === 'baseline' ? 'Baseline' : 'De-Biased'}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900/60">
                <tr>
                  <th className="px-4 py-3">Train → Test Pair</th>
                  <th className="px-3 py-3">Split</th>
                  {models.map((m) => (
                    <th key={m.key} className="px-3 py-3 text-right">
                      {m.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {pairs.map((p) => (
                  <tr
                    key={`${p.train}-${p.test}`}
                    className={p.scenario === 'in_distribution' ? 'bg-cyan-500/5' : ''}
                  >
                    <td className="px-4 py-2.5 font-medium">
                      {dsNames[p.train]} → {dsNames[p.test]}
                    </td>
                    <td className="px-3 py-2.5 text-[11px] text-slate-500">
                      {p.scenario === 'in_distribution' ? 'In-Dist (80/20)' : 'Cross-Dataset'}
                    </td>
                    {models.map((m) => {
                      const row = lookup(tag, p.train, p.test, m.key)
                      const val = row ? (row as any)[metric] : null
                      return (
                        <td
                          key={m.key}
                          onClick={() => row && setSelectedCm(row)}
                          className="cursor-pointer px-3 py-2.5 text-right font-mono hover:bg-indigo-500/10"
                        >
                          <span className="font-semibold">{fmtPct(val)}</span>
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ))}

      {/* Confusion Matrix Inspector */}
      {selectedCm && (
        <div className="card border-indigo-500/40 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold">
              Detailed Metrics &amp; Confusion Matrix — {selectedCm.model_name} ({selectedCm.tag}) ·{' '}
              {dsNames[selectedCm.train]} → {dsNames[selectedCm.test]}
            </h3>
            <button onClick={() => setSelectedCm(null)} className="text-xs text-slate-400 hover:text-white">
              Close
            </button>
          </div>
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            <div className="grid grid-cols-2 gap-2 text-center text-xs">
              <div className="rounded-lg bg-emerald-500/15 p-3">
                <p className="text-slate-400">True Negative (Benign)</p>
                <p className="mt-1 font-mono text-lg font-bold text-emerald-500">{fmtNum(selectedCm.tn)}</p>
              </div>
              <div className="rounded-lg bg-amber-500/15 p-3">
                <p className="text-slate-400">False Positive</p>
                <p className="mt-1 font-mono text-lg font-bold text-amber-500">{fmtNum(selectedCm.fp)}</p>
              </div>
              <div className="rounded-lg bg-rose-500/15 p-3">
                <p className="text-slate-400">False Negative (Missed Phish)</p>
                <p className="mt-1 font-mono text-lg font-bold text-rose-500">{fmtNum(selectedCm.fn)}</p>
              </div>
              <div className="rounded-lg bg-emerald-500/15 p-3">
                <p className="text-slate-400">True Positive (Phishing)</p>
                <p className="mt-1 font-mono text-lg font-bold text-emerald-500">{fmtNum(selectedCm.tp)}</p>
              </div>
            </div>
            <div className="space-y-1.5 font-mono text-xs">
              <p>
                Accuracy: <strong>{fmtPct(selectedCm.accuracy, 2)}</strong> (95% CI:{' '}
                {fmtPct(selectedCm.accuracy_ci_low, 2)} – {fmtPct(selectedCm.accuracy_ci_high, 2)})
              </p>
              <p>
                ROC-AUC: <strong>{fmtPct(selectedCm.roc_auc, 2)}</strong> (95% CI:{' '}
                {fmtPct(selectedCm.roc_auc_ci_low, 2)} – {fmtPct(selectedCm.roc_auc_ci_high, 2)})
              </p>
              <p>
                Precision: {fmtPct(selectedCm.precision, 2)} · Recall: {fmtPct(selectedCm.recall, 2)} · F1:{' '}
                {fmtPct(selectedCm.f1, 2)}
              </p>
              <p>
                FPR: {fmtPct(selectedCm.fpr, 2)} · FNR: {fmtPct(selectedCm.fnr, 2)} · Features:{' '}
                {selectedCm.n_features}
              </p>
              <p>
                Overlap Removed (Leakage Control): {fmtNum(selectedCm.overlap_removed)} URLs · Train Time:{' '}
                {selectedCm.train_seconds}s
              </p>
            </div>
          </div>
        </div>
      )}

      {/* ROC Curve + McNemar */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">ROC Curve — Baseline vs De-Biased</h3>
            <div className="flex gap-2 text-xs">
              <select
                value={curveModel}
                onChange={(e) => setCurveModel(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-800"
              >
                {models.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.name}
                  </option>
                ))}
              </select>
              <select
                value={curvePair}
                onChange={(e) => setCurvePair(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-800"
              >
                {pairs
                  .filter((p) => p.scenario === 'cross_dataset')
                  .map((p) => (
                    <option key={`${p.train}|${p.test}`} value={`${p.train}|${p.test}`}>
                      {dsNames[p.train]} → {dsNames[p.test]}
                    </option>
                  ))}
              </select>
            </div>
          </div>
          <div className="mt-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'FPR', position: 'insideBottom', offset: -2, fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }} />
                <Legend />
                <Line dataKey="Baseline" stroke="#f43f5e" dot={false} strokeWidth={2} />
                <Line dataKey="De-Biased" stroke="#10b981" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card p-5">
          <h3 className="text-sm font-semibold">McNemar's Paired Significance Test (Baseline vs De-Biased)</h3>
          <div className="mt-3 max-h-64 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-white text-slate-500 dark:bg-slate-900">
                <tr className="border-b border-slate-200 dark:border-slate-800">
                  <th className="py-2">Model</th>
                  <th className="py-2">Pair</th>
                  <th className="py-2">p-value</th>
                  <th className="py-2">Higher Acc</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {(data.mcnemar || []).map((m: any, i: number) => (
                  <tr key={i}>
                    <td className="py-1.5 font-medium">{m.model_name}</td>
                    <td className="py-1.5">
                      {dsNames[m.train] || m.train} → {dsNames[m.test] || m.test}
                    </td>
                    <td className="py-1.5 font-mono">{m.p_value < 0.0001 ? '< 0.0001' : m.p_value.toFixed(4)}</td>
                    <td className="py-1.5">
                      <span className={m.better === 'de-biased' ? 'badge-stable' : 'badge-shortcut'}>{m.better}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Temporal Evaluation + Custom Training Lab */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card p-5">
          <div className="flex items-center gap-2">
            <Clock className="h-4 w-4 text-cyan-500" />
            <h3 className="text-sm font-semibold">Temporal Evaluation</h3>
          </div>
          {temporal?.available ? (
            <div className="mt-3 text-xs">
              <p className="text-slate-500">Split: {temporal.split}</p>
              <pre className="mt-2 overflow-auto rounded bg-slate-950 p-3 font-mono text-[11px] text-slate-200">
                {JSON.stringify(temporal.rows, null, 2)}
              </pre>
            </div>
          ) : (
            <div className="mt-3">
              <Banner tone="info" title="Timestamps Unavailable — Transparently Reported">
                <p className="text-xs">
                  {temporal?.reason ||
                    'PhiUSIIL, URL-Phish, and PhishOFE do not contain reliable collection timestamps. DBPD explicitly marks temporal evaluation unavailable instead of fabricating dates.'}
                </p>
              </Banner>
            </div>
          )}
        </div>

        <div className="card p-5">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-indigo-500" />
            <h3 className="text-sm font-semibold">Custom Model Training Lab</h3>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Train a single classifier with custom hyperparameters and evaluate it across all other datasets.
          </p>
          <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
            <label>
              <span className="font-semibold">Classifier</span>
              <select
                value={qtModel}
                onChange={(e) => setQtModel(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
              >
                {models.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span className="font-semibold">Train Dataset</span>
              <select
                value={qtDataset}
                onChange={(e) => setQtDataset(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
              >
                {dsKeys.map((k) => (
                  <option key={k} value={k}>
                    {dsNames[k]}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span className="font-semibold">Mode</span>
              <select
                value={qtMode}
                onChange={(e) => setQtMode(e.target.value as any)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="debiased">De-Biased (Stable Features)</option>
                <option value="baseline">Baseline (All Features)</option>
              </select>
            </label>
            <label>
              <span className="font-semibold">Trees / Estimators</span>
              <input
                type="number"
                value={qtTrees}
                min={50}
                max={1000}
                step={50}
                onChange={(e) => setQtTrees(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
              />
            </label>
          </div>
          <button onClick={runQuickTrain} disabled={running} className="btn-primary mt-3 text-xs">
            <Play className="h-3.5 w-3.5" /> Train &amp; Save Model
          </button>
          {qtMsg && <p className="mt-2 text-xs text-cyan-500">{qtMsg}</p>}
        </div>
      </div>

      {/* Leakage Verification Proof */}
      {data.leakage_control?.length > 0 && (
        <div className="card p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-emerald-500">
            <ShieldCheck className="h-4 w-4" /> Leakage-Control Audit Verified (All Pairs Disjoint)
          </div>
          <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-slate-500">
            {data.leakage_control.map((l: any, i: number) => (
              <span key={i} className="rounded-md bg-slate-100 px-2.5 py-1 dark:bg-slate-800">
                {dsNames[l.train] || l.train}→{dsNames[l.test] || l.test}: removed{' '}
                <strong>{fmtNum(l.overlapping_urls_removed)}</strong> overlaps
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
