import React, { useEffect, useMemo, useState } from 'react'
import { ArrowDown, ArrowUp, ArrowUpDown, Download, Info, Search, Sliders, X } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Banner, EmptyState, Spinner } from '../components/Ui'
import { useJob } from '../hooks/useJob'
import { api, csvUrl } from '../services/api'
import { FSSFeature } from '../types/dbpd'

export function FssPage() {
  const { version } = useJob()
  const [data, setData] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')
  const [verdictFilter, setVerdictFilter] = useState<'ALL' | 'STABLE' | 'SHORTCUT'>('ALL')
  const [sortCol, setSortCol] = useState<string>('fss')
  const [sortAsc, setSortAsc] = useState(false)
  const [selected, setSelected] = useState<FSSFeature | null>(null)

  // De-biasing simulator state
  const [method, setMethod] = useState<'mask' | 'weight'>('mask')
  const [threshold, setThreshold] = useState<number>(50)
  const [weightPower, setWeightPower] = useState<number>(1.0)
  const [simResult, setSimResult] = useState<any>(null)
  const [simLoading, setSimLoading] = useState(false)

  useEffect(() => {
    setLoading(true)
    api
      .fss()
      .then((r) => {
        setData(r)
        if (r?.fss_percentile_threshold) setThreshold(Math.round(r.fss_percentile_threshold))
      })
      .catch(() => setData(null))
      .finally(() => setLoading(false))
  }, [version])

  const dsKeys = useMemo(() => Object.keys(data?.datasets || {}), [data])

  const sorted = useMemo(() => {
    if (!data?.features) return []
    let list: FSSFeature[] = [...data.features]
    if (verdictFilter !== 'ALL') list = list.filter((f) => f.verdict === verdictFilter)
    if (search.trim()) {
      const q = search.toLowerCase()
      list = list.filter(
        (f) => f.feature.toLowerCase().includes(q) || (f.group || '').toLowerCase().includes(q)
      )
    }
    list.sort((a, b) => {
      const va = a[sortCol] ?? -999
      const vb = b[sortCol] ?? -999
      if (typeof va === 'string') return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va)
      return sortAsc ? va - vb : vb - va
    })
    return list
  }, [data, verdictFilter, search, sortCol, sortAsc])

  const top15 = useMemo(
    () =>
      (data?.features || [])
        .slice(0, 15)
        .map((f: FSSFeature) => ({ feature: f.feature, FSS: Number(f.fss.toFixed(1)) })),
    [data]
  )
  const bot15 = useMemo(
    () =>
      [...(data?.features || [])]
        .slice(-15)
        .reverse()
        .map((f: FSSFeature) => ({ feature: f.feature, FSS: Number(f.fss.toFixed(1)) })),
    [data]
  )

  const runSim = async () => {
    setSimLoading(true)
    try {
      const res = await api.analyzeDebias({
        method,
        debias: method === 'mask' ? { fss_threshold: threshold } : { weight_power: weightPower },
      })
      setSimResult(res)
    } finally {
      setSimLoading(false)
    }
  }

  const toggleSort = (col: string) => {
    if (sortCol === col) setSortAsc(!sortAsc)
    else {
      setSortCol(col)
      setSortAsc(false)
    }
  }

  const dirArrow = (d: number) =>
    d === 1 ? (
      <span className="inline-flex items-center font-bold text-rose-500" title="Higher value → Phishing">
        <ArrowUp className="h-3.5 w-3.5" />+
      </span>
    ) : d === -1 ? (
      <span className="inline-flex items-center font-bold text-sky-500" title="Higher value → Benign">
        <ArrowDown className="h-3.5 w-3.5" />−
      </span>
    ) : (
      <span className="text-slate-400" title="Negligible / constant">
        ∅
      </span>
    )

  if (loading) return <Spinner label="Loading Feature Stability Scores..." />
  if (!data)
    return (
      <EmptyState
        title="Feature Stability Scores Not Computed Yet"
        description="Run the DBPD pipeline from the Dashboard to compute FSS across all datasets."
      />
    )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold">Feature Stability Score (FSS) &amp; Shortcut Detection</h2>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Quantifying cross-dataset direction consistency &amp; effect-size stability to separate genuine phishing signals from dataset-specific shortcuts.
          </p>
        </div>
        <a href={csvUrl('feature_stability_scores.csv')} className="btn-secondary text-xs">
          <Download className="h-3.5 w-3.5" /> Download FSS CSV
        </a>
      </div>

      {/* Formula + Temporal Notice */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="card p-4 lg:col-span-2">
          <p className="text-xs font-semibold uppercase tracking-wider text-indigo-500">FSS Mathematical Definition</p>
          <p className="mt-1.5 font-mono text-xs text-slate-700 dark:text-slate-200">
            FSS = 100 × (w_d · DirectionConsistency + w_e · EffectStability + w_t · Temporal) / Σ(available weights)
          </p>
          <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400">
            Verdict <span className="font-semibold text-rose-500">SHORTCUT</span> if Direction Consistency &lt; 1.0 OR
            FSS ≤ 30th percentile ({data.fss_percentile_threshold?.toFixed(1)}). Thresholds are configurable
            experimental choices; flagged features represent potential shortcuts requiring investigation.
          </p>
        </div>
        <div className="card p-4">
          <p className="text-xs font-semibold uppercase tracking-wider text-cyan-500">Summary Split</p>
          <div className="mt-2 flex items-baseline gap-4">
            <div>
              <span className="text-2xl font-bold text-emerald-500">{data.n_stable}</span>
              <span className="ml-1.5 text-xs text-slate-500">STABLE</span>
            </div>
            <div>
              <span className="text-2xl font-bold text-rose-500">{data.n_shortcut}</span>
              <span className="ml-1.5 text-xs text-slate-500">SHORTCUT</span>
            </div>
          </div>
          <p className="mt-2 text-xs text-slate-500">
            Temporal stability:{' '}
            <span className="font-semibold">
              {data.temporal_available ? 'Available' : 'Unavailable (no timestamps — excluded from normalization)'}
            </span>
          </p>
        </div>
      </div>

      {/* Top 15 Stable vs Bottom 15 Shortcuts */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card p-5">
          <h3 className="mb-3 text-sm font-semibold text-emerald-600 dark:text-emerald-400">
            Top 15 Most Stable Features (Highest FSS)
          </h3>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={top15} layout="vertical" margin={{ left: 20, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={145} tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }} />
                <Bar dataKey="FSS" fill="#10b981" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card p-5">
          <h3 className="mb-3 text-sm font-semibold text-rose-600 dark:text-rose-400">
            Bottom 15 Features (Lowest FSS / Potential Shortcuts)
          </h3>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={bot15} layout="vertical" margin={{ left: 20, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={145} tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }} />
                <Bar dataKey="FSS" fill="#f43f5e" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Sortable Full FSS Table */}
      <div className="card overflow-hidden">
        <div className="card-header flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold">All Features ({sorted.length}) — Click any row to inspect</h3>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <div className="relative">
              <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search feature..."
                className="rounded-lg border border-slate-300 bg-white py-1.5 pl-8 pr-3 dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
            {(['ALL', 'STABLE', 'SHORTCUT'] as const).map((v) => (
              <button
                key={v}
                onClick={() => setVerdictFilter(v)}
                className={`rounded-lg px-3 py-1.5 font-medium transition ${
                  verdictFilter === v
                    ? 'bg-indigo-600 text-white'
                    : 'border border-slate-300 text-slate-600 dark:border-slate-700 dark:text-slate-300'
                }`}
              >
                {v}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900/60">
              <tr>
                {[
                  ['rank', '#'],
                  ['feature', 'Feature'],
                  ['fss', 'FSS'],
                  ['direction_consistency', 'Dir. Cons.'],
                  ['mean_effect', 'Mean Effect'],
                  ['min_effect', 'Min Effect'],
                ].map(([col, label]) => (
                  <th
                    key={col}
                    onClick={() => toggleSort(col)}
                    className="cursor-pointer select-none px-4 py-3 font-semibold hover:text-indigo-500"
                  >
                    <span className="inline-flex items-center gap-1">
                      {label} <ArrowUpDown className="h-3 w-3" />
                    </span>
                  </th>
                ))}
                {dsKeys.map((k) => (
                  <th key={k} className="px-3 py-3 text-center font-semibold">
                    {data.datasets[k]}
                  </th>
                ))}
                <th className="px-4 py-3 font-semibold">Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {sorted.map((r) => (
                <tr
                  key={r.feature}
                  onClick={() => setSelected(r)}
                  className="cursor-pointer transition hover:bg-indigo-500/5"
                >
                  <td className="px-4 py-2.5 font-mono text-slate-500">{r.rank}</td>
                  <td className="px-4 py-2.5">
                    <p className="font-semibold text-slate-900 dark:text-slate-100">{r.feature}</p>
                    <p className="text-[11px] text-slate-500">{r.group}</p>
                  </td>
                  <td className="px-4 py-2.5 font-mono font-bold">{r.fss.toFixed(1)}</td>
                  <td className="px-4 py-2.5 font-mono">{(r.direction_consistency * 100).toFixed(0)}%</td>
                  <td className="px-4 py-2.5 font-mono">{r.mean_effect.toFixed(3)}</td>
                  <td className="px-4 py-2.5 font-mono">{r.min_effect.toFixed(3)}</td>
                  {dsKeys.map((k) => (
                    <td key={k} className="px-3 py-2.5 text-center">
                      {dirArrow(r[`direction_${k}`])}
                    </td>
                  ))}
                  <td className="px-4 py-2.5">
                    <span className={r.verdict === 'STABLE' ? 'badge-stable' : 'badge-shortcut'}>{r.verdict}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Interactive De-Biasing Engine Simulator */}
      <div className="card p-5">
        <div className="flex items-center gap-2">
          <Sliders className="h-4 w-4 text-indigo-500" />
          <h3 className="text-sm font-semibold">Interactive De-Biasing Engine Preview</h3>
        </div>
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
          Compare Method A (Feature Masking) and Method B (Model-Specific Reliability Down-Weighting). Tree models use
          subspace inclusion / native feature weights — never naive column scaling.
        </p>

        <div className="mt-4 flex flex-wrap items-end gap-4 text-xs">
          <div>
            <label className="block font-semibold">De-Biasing Method</label>
            <select
              value={method}
              onChange={(e) => setMethod(e.target.value as any)}
              className="mt-1 rounded-lg border border-slate-300 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="mask">Method A: Feature Masking (Threshold)</option>
              <option value="weight">Method B: Reliability Down-Weighting</option>
            </select>
          </div>
          {method === 'mask' ? (
            <div>
              <label className="block font-semibold">FSS Threshold: {threshold}</label>
              <input
                type="range"
                min={0}
                max={95}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="mt-2 w-48"
              />
            </div>
          ) : (
            <div>
              <label className="block font-semibold">Weight Power (FSS/100)^p: {weightPower.toFixed(1)}</label>
              <input
                type="range"
                min={0.5}
                max={3}
                step={0.1}
                value={weightPower}
                onChange={(e) => setWeightPower(Number(e.target.value))}
                className="mt-2 w-48"
              />
            </div>
          )}
          <button onClick={runSim} disabled={simLoading} className="btn-primary text-xs">
            {simLoading ? 'Computing...' : 'Preview Feature Plan'}
          </button>
        </div>

        {simResult && (
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 text-xs">
              <p className="font-semibold text-emerald-500">
                Retained Features ({simResult.n_selected})
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {simResult.plan.selected_features.map((f: string) => (
                  <span key={f} className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px]">
                    {f}
                    {method === 'weight' && ` (${simResult.plan.weights[f]?.toFixed(2)})`}
                  </span>
                ))}
              </div>
            </div>
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/5 p-3 text-xs">
              <p className="font-semibold text-rose-500">Removed Features ({simResult.n_removed})</p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {simResult.plan.removed_features.length ? (
                  simResult.plan.removed_features.map((f: string) => (
                    <span key={f} className="rounded bg-rose-500/15 px-2 py-0.5 font-mono text-[11px]">
                      {f}
                    </span>
                  ))
                ) : (
                  <span className="text-slate-500">None (all features weighted down instead of dropped)</span>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Feature Inspector Popup */}
      {selected && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onClick={() => setSelected(null)}>
          <div className="card w-full max-w-2xl p-6" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-start justify-between">
              <div>
                <div className="flex items-center gap-2">
                  <h3 className="text-lg font-bold">{selected.feature}</h3>
                  <span className={selected.verdict === 'STABLE' ? 'badge-stable' : 'badge-shortcut'}>
                    {selected.verdict}
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-500">{selected.description}</p>
              </div>
              <button onClick={() => setSelected(null)}>
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="mt-4 grid grid-cols-3 gap-3 text-xs">
              <div className="rounded-lg bg-slate-100 p-3 dark:bg-slate-800">
                <p className="text-slate-500">FSS Score</p>
                <p className="mt-0.5 font-mono text-lg font-bold">{selected.fss.toFixed(2)}</p>
              </div>
              <div className="rounded-lg bg-slate-100 p-3 dark:bg-slate-800">
                <p className="text-slate-500">Direction Consistency</p>
                <p className="mt-0.5 font-mono text-lg font-bold">
                  {(selected.direction_consistency * 100).toFixed(0)}%
                </p>
              </div>
              <div className="rounded-lg bg-slate-100 p-3 dark:bg-slate-800">
                <p className="text-slate-500">Domain Sensitivity</p>
                <p className="mt-0.5 font-mono text-lg font-bold">
                  {selected.domain_sensitivity !== null && selected.domain_sensitivity !== undefined
                    ? selected.domain_sensitivity.toFixed(2)
                    : '—'}
                </p>
              </div>
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-2">Dataset</th>
                    <th className="py-2">Univariate AUC</th>
                    <th className="py-2">Effect |2·AUC−1|</th>
                    <th className="py-2">Point-Biserial r</th>
                    <th className="py-2">Direction</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 font-mono dark:divide-slate-800">
                  {dsKeys.map((k) => (
                    <tr key={k}>
                      <td className="py-2 font-sans font-medium">{data.datasets[k]}</td>
                      <td className="py-2">{selected[`auc_${k}`]?.toFixed(4) ?? '—'}</td>
                      <td className="py-2">{selected[`effect_${k}`]?.toFixed(4) ?? '—'}</td>
                      <td className="py-2">{selected[`pbcorr_${k}`]?.toFixed(4) ?? '—'}</td>
                      <td className="py-2">{dirArrow(selected[`direction_${k}`])}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <Banner tone={selected.verdict === 'STABLE' ? 'success' : 'warning'} title="Shortcut Analysis Explanation">
              <p className="text-xs">{selected.explanation}</p>
            </Banner>
          </div>
        </div>
      )}
    </div>
  )
}
