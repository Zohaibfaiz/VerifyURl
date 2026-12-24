import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Database,
  Layers,
  Loader2,
  Play,
  Settings2,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Banner, EmptyState, KpiCard, Spinner, fmtNum, fmtPct } from '../components/Ui'
import { useJob } from '../hooks/useJob'
import { api } from '../services/api'

export function DashboardPage() {
  const { job, running, version, watchJob } = useJob()
  const [summary, setSummary] = useState<any>(null)
  const [eda, setEda] = useState<any>(null)
  const [cross, setCross] = useState<any>(null)
  const [fss, setFss] = useState<any>(null)
  const [exps, setExps] = useState<any[]>([])
  const [defaults, setDefaults] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [err, setErr] = useState<string | null>(null)

  // Pipeline run configuration
  const [showConfig, setShowConfig] = useState(false)
  const [sampleSize, setSampleSize] = useState(20000)
  const [selectedModels, setSelectedModels] = useState<string[]>(['logreg', 'rf', 'lgbm', 'xgb', 'mlp'])
  const [selectedDatasets, setSelectedDatasets] = useState<string[]>(['phiusiil', 'urlphish', 'phishofe'])
  const [fssMode, setFssMode] = useState<'leave_target_out' | 'global'>('leave_target_out')
  const [includeWeighting, setIncludeWeighting] = useState(false)
  const [runShap, setRunShap] = useState(true)
  const [seed, setSeed] = useState(42)

  useEffect(() => {
    setLoading(true)
    Promise.all([
      api.summary().catch(() => null),
      api.defaults().catch(() => null),
      api.experiments().then((r) => r.experiments || []).catch(() => []),
      api.eda().catch(() => null),
      api.crossDataset().catch(() => null),
      api.fss().catch(() => null),
    ]).then(([s, d, e, ed, cr, fs]) => {
      setSummary(s)
      setDefaults(d)
      setExps(e)
      setEda(ed)
      setCross(cr)
      setFss(fs)
      setLoading(false)
    })
  }, [version])

  const startRun = async () => {
    setErr(null)
    try {
      const res = await api.runPipeline({
        datasets: selectedDatasets,
        models: selectedModels,
        sample_size: sampleSize || null,
        fss_mode: fssMode,
        include_weighting: includeWeighting,
        run_shap: runShap,
        seed,
      })
      watchJob(res.job_id)
    } catch (e: any) {
      setErr(e.message)
    }
  }

  const toggleItem = (list: string[], setList: (v: string[]) => void, val: string, min = 1) => {
    if (list.includes(val)) {
      if (list.length > min) setList(list.filter((x) => x !== val))
    } else {
      setList([...list, val])
    }
  }

  // Model comparison chart data (cross-dataset averages)
  const modelChartData = React.useMemo(() => {
    if (!cross?.rows) return []
    const rows = cross.rows.filter((r: any) => r.scenario === 'cross_dataset')
    const byModel: Record<string, any> = {}
    for (const r of rows) {
      if (!byModel[r.model_name]) {
        byModel[r.model_name] = { name: r.model_name, bSum: 0, bN: 0, dSum: 0, dN: 0 }
      }
      if (r.tag === 'baseline') {
        byModel[r.model_name].bSum += r.accuracy
        byModel[r.model_name].bN += 1
      } else if (r.tag === 'debiased') {
        byModel[r.model_name].dSum += r.accuracy
        byModel[r.model_name].dN += 1
      }
    }
    return Object.values(byModel).map((m: any) => ({
      model: m.name,
      Baseline: m.bN ? Number(((m.bSum / m.bN) * 100).toFixed(2)) : 0,
      'De-Biased': m.dN ? Number(((m.dSum / m.dN) * 100).toFixed(2)) : 0,
    }))
  }, [cross])

  const fssChartData = React.useMemo(() => {
    if (!fss?.features) return []
    const top = fss.features.slice(0, 6)
    const bot = fss.features.slice(-6)
    return [...top, ...bot].map((f: any) => ({
      feature: f.feature.length > 18 ? f.feature.slice(0, 17) + '…' : f.feature,
      FSS: Number(f.fss.toFixed(1)),
      verdict: f.verdict,
    }))
  }, [fss])

  const ready = summary?.ready === true
  const hl = summary?.headline
  const fixed3 = summary?.attack_headline?.fixed?.['3'] || summary?.attack_headline?.fixed?.['5']
  const fixedK = summary?.attack_headline?.fixed?.['3'] ? 3 : 5

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="relative overflow-hidden rounded-2xl border border-indigo-500/30 bg-gradient-to-br from-slate-900 via-indigo-950/90 to-slate-900 p-6 text-white shadow-lg">
        <div className="flex flex-col justify-between gap-5 lg:flex-row lg:items-center">
          <div className="max-w-2xl">
            <div className="inline-flex items-center gap-2 rounded-full bg-cyan-500/15 px-3 py-1 text-xs font-semibold text-cyan-300 ring-1 ring-cyan-400/30">
              <ShieldCheck className="h-3.5 w-3.5" /> Detecting Shortcut Learning in Phishing ML
            </div>
            <h2 className="mt-3 text-2xl font-extrabold tracking-tight sm:text-3xl">
              VerifyURL — Researcher Studio
            </h2>
            <p className="mt-1.5 text-sm text-slate-300">
              Feature-Stability-Aware Cross-Dataset Evaluation of URL-Based Phishing Classifiers — evaluating{' '}
              <span className="font-semibold text-cyan-300">PhiUSIIL</span>,{' '}
              <span className="font-semibold text-cyan-300">URL-Phish</span>, and{' '}
              <span className="font-semibold text-cyan-300">PhishOFE</span> across 5 classifier families.
            </p>
            <p className="mt-2 text-xs text-slate-400">
              Authors: <span className="font-semibold text-slate-200">M. Zohaib (FA23-BSE-048)</span> &amp;{' '}
              <span className="font-semibold text-slate-200">Abdul Rehman (FA23-BSE-021)</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={() => setShowConfig((s) => !s)}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800/80 px-3.5 py-2.5 text-sm font-medium text-slate-200 transition hover:bg-slate-700"
            >
              <SlidersHorizontal className="h-4 w-4" /> Configure
            </button>
            <button
              onClick={startRun}
              disabled={running}
              className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/25 transition hover:from-indigo-400 hover:to-cyan-400 disabled:opacity-60"
            >
              {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {running ? 'Pipeline Running...' : 'Run Full Pipeline'}
            </button>
          </div>
        </div>

        {/* Collapsible Pipeline Config */}
        {showConfig && (
          <div className="mt-5 grid gap-4 rounded-xl border border-slate-700/80 bg-slate-950/70 p-4 text-xs sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <p className="font-semibold text-slate-200">Datasets (min 2)</p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {['phiusiil', 'urlphish', 'phishofe'].map((k) => (
                  <button
                    key={k}
                    onClick={() => toggleItem(selectedDatasets, setSelectedDatasets, k, 2)}
                    className={`rounded-md px-2.5 py-1 font-medium transition ${
                      selectedDatasets.includes(k)
                        ? 'bg-indigo-600 text-white'
                        : 'bg-slate-800 text-slate-400 hover:text-white'
                    }`}
                  >
                    {k === 'phiusiil' ? 'PhiUSIIL' : k === 'urlphish' ? 'URL-Phish' : 'PhishOFE'}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <p className="font-semibold text-slate-200">Classifiers</p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {['logreg', 'rf', 'lgbm', 'xgb', 'mlp'].map((m) => (
                  <button
                    key={m}
                    onClick={() => toggleItem(selectedModels, setSelectedModels, m, 1)}
                    className={`rounded-md px-2 py-1 font-medium transition ${
                      selectedModels.includes(m)
                        ? 'bg-cyan-600 text-white'
                        : 'bg-slate-800 text-slate-400 hover:text-white'
                    }`}
                  >
                    {m.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <label className="block">
                <span className="font-semibold text-slate-200">Train Cap / Dataset</span>
                <select
                  value={sampleSize}
                  onChange={(e) => setSampleSize(Number(e.target.value))}
                  className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100"
                >
                  <option value={5000}>5,000 (Fast demo)</option>
                  <option value={20000}>20,000 (Standard research)</option>
                  <option value={50000}>50,000 (Large)</option>
                  <option value={0}>All rows (Full dataset)</option>
                </select>
              </label>
              <label className="block">
                <span className="font-semibold text-slate-200">FSS Selection Mode</span>
                <select
                  value={fssMode}
                  onChange={(e) => setFssMode(e.target.value as any)}
                  className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100"
                >
                  <option value="leave_target_out">Leave-Target-Out (Leakage-Free)</option>
                  <option value="global">Global FSS (All Datasets)</option>
                </select>
              </label>
            </div>

            <div className="space-y-2">
              <label className="flex items-center gap-2 text-slate-200">
                <input
                  type="checkbox"
                  checked={includeWeighting}
                  onChange={(e) => setIncludeWeighting(e.target.checked)}
                  className="rounded border-slate-600 bg-slate-800 text-indigo-500"
                />
                Include Method B (Down-Weighting)
              </label>
              <label className="flex items-center gap-2 text-slate-200">
                <input
                  type="checkbox"
                  checked={runShap}
                  onChange={(e) => setRunShap(e.target.checked)}
                  className="rounded border-slate-600 bg-slate-800 text-indigo-500"
                />
                Compute SHAP Explainability
              </label>
              <label className="flex items-center gap-2 text-slate-200">
                <span>Seed:</span>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="w-20 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                />
              </label>
            </div>
          </div>
        )}
      </div>

      {err && <Banner tone="danger" title="Pipeline Error">{err}</Banner>}

      {/* Live Job Progress */}
      {job && (job.status === 'queued' || job.status === 'running' || job.status === 'failed') && (
        <div className="card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              {job.status === 'failed' ? (
                <AlertTriangle className="h-5 w-5 text-rose-500" />
              ) : (
                <Loader2 className="h-5 w-5 animate-spin text-indigo-500" />
              )}
              <div>
                <p className="text-sm font-semibold">{job.step_label || job.kind || 'Background Job'}</p>
                <p className="text-xs text-slate-500 dark:text-slate-400">{job.message}</p>
              </div>
            </div>
            <span className="font-mono text-sm font-bold text-indigo-500 dark:text-cyan-400">
              {job.percent?.toFixed(1)}%
            </span>
          </div>
          <div className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div
              className={`h-full transition-all duration-300 ${
                job.status === 'failed' ? 'bg-rose-500' : 'bg-gradient-to-r from-indigo-500 to-cyan-400'
              }`}
              style={{ width: `${job.percent || 0}%` }}
            />
          </div>
          {job.error && <p className="mt-2 text-xs text-rose-500">{job.error}</p>}
          {job.logs && job.logs.length > 0 && (
            <pre className="mt-3 max-h-40 overflow-y-auto rounded-lg bg-slate-950 p-3 font-mono text-[11px] text-slate-300">
              {job.logs.slice(-12).join('\n')}
            </pre>
          )}
        </div>
      )}

      {loading ? (
        <Spinner label="Loading real experiment telemetry..." />
      ) : !ready ? (
        <EmptyState
          title="No Pipeline Results Yet"
          description="Click 'Run Full Pipeline' above to download PhiUSIIL, URL-Phish, and PhishOFE, run EDA, compute Feature Stability Scores, train all 5 classifiers across 6 cross-dataset pairs, and run the shortcut-flip attack."
          actionLabel="Run Full Pipeline"
          onAction={startRun}
        />
      ) : (
        <>
          {/* 4 Main KPI Cards */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              label="Datasets Loaded"
              value={summary.totals?.datasets ?? Object.keys(summary.datasets || {}).length}
              sub={`${fmtNum(summary.totals?.urls_processed)} clean URLs (${fmtNum(summary.totals?.phishing_samples)} phish)`}
              icon={<Database className="h-5 w-5" />}
              accent="indigo"
            />
            <KpiCard
              label="URL Features Extracted"
              value={summary.n_features ?? '—'}
              sub="Consistent lexical & structural extractor"
              icon={<Layers className="h-5 w-5" />}
              accent="cyan"
            />
            <KpiCard
              label="Stable Features (FSS)"
              value={summary.fss?.n_stable ?? '—'}
              sub="Consistent direction & effect across datasets"
              icon={<CheckCircle2 className="h-5 w-5" />}
              accent="emerald"
            />
            <KpiCard
              label="Shortcut Features Flagged"
              value={summary.fss?.n_shortcut ?? '—'}
              sub={`${summary.n_models_trained ?? 0} models evaluated · ${exps.length} runs`}
              icon={<ShieldAlert className="h-5 w-5" />}
              accent="rose"
            />
          </div>

          {/* Headline Research Callouts */}
          <div className="grid gap-4 lg:grid-cols-2">
            {hl && (
              <div className="card border-l-4 border-l-amber-500 p-5">
                <p className="text-xs font-semibold uppercase tracking-wider text-amber-600 dark:text-amber-400">
                  Generalization Gap (Real Computed Result)
                </p>
                <p className="mt-1.5 text-lg font-bold">
                  In-distribution baseline accuracy is{' '}
                  <span className="text-cyan-600 dark:text-cyan-400">
                    {fmtPct(hl.in_distribution_accuracy_baseline)}
                  </span>
                  , dropping to{' '}
                  <span className="text-rose-600 dark:text-rose-400">
                    {fmtPct(hl.cross_dataset_accuracy_baseline)}
                  </span>{' '}
                  cross-dataset ({(hl.accuracy_drop * 100).toFixed(1)} pp drop)
                </p>
                <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400">
                  De-biased cross-dataset mean: Accuracy {fmtPct(hl.cross_dataset_accuracy_debiased)} · F1{' '}
                  {fmtPct(hl.cross_dataset_f1_debiased)} · ROC-AUC {fmtPct(hl.cross_dataset_auc_debiased)} (vs baseline
                  ROC-AUC {fmtPct(hl.cross_dataset_auc_baseline)}).
                </p>
              </div>
            )}

            {fixed3 && (
              <div className="card border-l-4 border-l-emerald-500 p-5">
                <p className="text-xs font-semibold uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
                  Shortcut-Flip Robustness (RF · Flip {fixedK} Features)
                </p>
                <p className="mt-1.5 text-lg font-bold">
                  Evasion rate moves from{' '}
                  <span className="text-rose-600 dark:text-rose-400">{fmtPct(fixed3.baseline_evasion)}</span>{' '}
                  (baseline) to{' '}
                  <span className="text-emerald-600 dark:text-emerald-400">{fmtPct(fixed3.debiased_evasion)}</span>{' '}
                  (de-biased)
                </p>
                <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400">
                  Net evasion change:{' '}
                  <span className="font-semibold text-slate-800 dark:text-slate-200">
                    {fixed3.evasion_drop >= 0 ? '−' : '+'}
                    {Math.abs(fixed3.evasion_drop * 100).toFixed(1)} percentage points
                  </span>{' '}
                  across all cross-dataset test pairs.{' '}
                  <Link to="/admin/robustness" className="text-indigo-500 underline">
                    Inspect full attack matrix →
                  </Link>
                </p>
              </div>
            )}
          </div>

          {summary.warnings?.length > 0 && (
            <Banner tone="warning" title="Methodological & Data Notices">
              <ul className="list-disc space-y-0.5 pl-4 text-xs">
                {summary.warnings.map((w: string, i: number) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </Banner>
          )}

          {/* Charts Row */}
          <div className="grid gap-6 lg:grid-cols-2">
            {/* Dataset Distribution */}
            <div className="card p-5">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold">Dataset Class Distribution (Cleaned)</h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Normalized labels: 1 = Phishing, 0 = Benign
                  </p>
                </div>
                <Link to="/admin/datasets" className="text-xs font-medium text-indigo-500 hover:underline">
                  Datasets &amp; EDA →
                </Link>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={eda?.class_counts || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                    <XAxis dataKey="dataset" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }}
                    />
                    <Legend />
                    <Bar dataKey="benign" name="Benign" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="phishing" name="Phishing" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Cross-dataset Model Comparison */}
            <div className="card p-5">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold">Cross-Dataset Accuracy by Classifier</h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">Mean across all 6 unseen train→test pairs</p>
                </div>
                <Link to="/admin/evaluation" className="text-xs font-medium text-indigo-500 hover:underline">
                  Full Matrix →
                </Link>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                    <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }}
                    />
                    <Legend />
                    <Bar dataKey="Baseline" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="De-Biased" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* FSS Preview + Recent Activity */}
          <div className="grid gap-6 lg:grid-cols-3">
            <div className="card p-5 lg:col-span-2">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold">Feature Stability Score (Top 6 Stable vs Bottom 6 Shortcuts)</h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">Normalized 0–100 stability across datasets</p>
                </div>
                <Link to="/admin/fss" className="text-xs font-medium text-indigo-500 hover:underline">
                  Explore all {summary.n_features} features →
                </Link>
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={fssChartData} layout="vertical" margin={{ left: 30, right: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                    <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={125} tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }}
                    />
                    <Bar dataKey="FSS" fill="#6366f1" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card flex flex-col justify-between p-5">
              <div>
                <h3 className="text-sm font-semibold">Quick Actions &amp; Recent Runs</h3>
                <div className="mt-3 space-y-2">
                  {[
                    { to: '/admin/shap', label: 'Test a Live URL (SHAP)', icon: Settings2 },
                    { to: '/admin/fss', label: 'Inspect Shortcut Features', icon: BarChart3 },
                    { to: '/admin/robustness', label: 'Shortcut-Flip Attack Lab', icon: ShieldAlert },
                    { to: '/admin/reports', label: 'Download CSV / PDF / Excel', icon: ArrowRight },
                  ].map(({ to, label, icon: Icon }) => (
                    <Link
                      key={to}
                      to={to}
                      className="flex items-center justify-between rounded-lg border border-slate-200 px-3.5 py-2.5 text-xs font-medium transition hover:border-indigo-500 hover:bg-indigo-500/5 dark:border-slate-800"
                    >
                      <span className="flex items-center gap-2">
                        <Icon className="h-4 w-4 text-indigo-500" /> {label}
                      </span>
                      <ArrowRight className="h-3.5 w-3.5 text-slate-400" />
                    </Link>
                  ))}
                </div>

                <h4 className="mt-5 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Recent Experiments
                </h4>
                <div className="mt-2 space-y-1.5">
                  {exps.slice(0, 4).map((e) => (
                    <div
                      key={e.id}
                      className="flex items-center justify-between rounded-lg bg-slate-100/70 px-3 py-2 text-xs dark:bg-slate-800/60"
                    >
                      <div className="min-w-0">
                        <p className="truncate font-medium">{e.name}</p>
                        <p className="text-[11px] text-slate-500">
                          ID {e.id} · seed {e.random_seed} · {e.duration_seconds ? `${e.duration_seconds}s` : e.status}
                        </p>
                      </div>
                      <span
                        className={`ml-2 shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          e.status === 'completed'
                            ? 'bg-emerald-500/15 text-emerald-500'
                            : e.status === 'failed'
                              ? 'bg-rose-500/15 text-rose-500'
                              : 'bg-amber-500/15 text-amber-500'
                        }`}
                      >
                        {e.status}
                      </span>
                    </div>
                  ))}
                  {exps.length === 0 && <p className="text-xs text-slate-500">No experiments recorded yet.</p>}
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
