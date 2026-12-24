import React, { useEffect, useMemo, useState } from 'react'
import { Download, Play, ShieldAlert, ShieldCheck } from 'lucide-react'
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
import { Banner, EmptyState, Spinner, fmtNum, fmtPct } from '../components/Ui'
import { useJob } from '../hooks/useJob'
import { api, csvUrl } from '../services/api'
import { AttackRow } from '../types/dbpd'

const CONTROLLABLE_CHOICES = [
  'URLLength',
  'NoOfSubDomain',
  'IsHTTPS',
  'NoOfObfuscatedChar',
  'NoOfDegitsInURL',
  'NoOfQMarkInURL',
  'NoOfEqualsInURL',
  'NoOfAmpersandInURL',
  'NoOfOtherSpecialCharsInURL',
  'SpacialCharRatioInURL',
  'HasWWW',
  'NoOfDotsInURL',
  'NoOfSlashesInURL',
  'PathLength',
]

export function RobustnessPage() {
  const { running, version, watchJob } = useJob()
  const [data, setData] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [mode, setMode] = useState<'fixed' | 'adaptive'>('fixed')
  const [model, setModel] = useState('rf')
  const [k, setK] = useState(3)

  // Custom attack runner
  const [cTrain, setCTrain] = useState('phiusiil')
  const [cTest, setCTest] = useState('urlphish')
  const [cFeats, setCFeats] = useState<string[]>(['IsHTTPS', 'NoOfSubDomain', 'NoOfDotsInURL'])
  const [cMsg, setCMsg] = useState<string | null>(null)

  useEffect(() => {
    setLoading(true)
    api
      .shortcutAttack()
      .then((r) => {
        setData(r)
        if (r?.rows?.length) {
          const ks = Array.from(new Set(r.rows.map((x: AttackRow) => x.k))).sort() as number[]
          if (ks.length && !ks.includes(k)) setK(ks[0])
        }
      })
      .catch(() => setData(null))
      .finally(() => setLoading(false))
  }, [version])

  const dsNames: Record<string, string> = data?.datasets || {}
  const dsKeys = Object.keys(dsNames)

  const models = useMemo(() => {
    const map = new Map<string, string>()
    for (const r of data?.rows || []) map.set(r.model, r.model_name)
    return Array.from(map.entries()).map(([key, name]) => ({ key, name }))
  }, [data])

  const ks = useMemo(
    () => Array.from(new Set((data?.rows || []).map((r: AttackRow) => r.k))).sort((a: any, b: any) => a - b) as number[],
    [data]
  )

  const filtered: AttackRow[] = useMemo(
    () => (data?.rows || []).filter((r: AttackRow) => r.attack_mode === mode && r.model === model && r.k === k),
    [data, mode, model, k]
  )

  const avgBase = filtered.length
    ? filtered.reduce((s, r) => s + r.baseline_evasion, 0) / filtered.length
    : null
  const avgDeb = filtered.length
    ? filtered.reduce((s, r) => s + r.debiased_evasion, 0) / filtered.length
    : null
  const avgDrop = avgBase !== null && avgDeb !== null ? avgBase - avgDeb : null

  const chartData = useMemo(
    () =>
      filtered.map((r) => ({
        pair: `${dsNames[r.train] || r.train} → ${dsNames[r.test] || r.test}`,
        'Baseline Evasion %': Number((r.baseline_evasion * 100).toFixed(1)),
        'De-Biased Evasion %': Number((r.debiased_evasion * 100).toFixed(1)),
      })),
    [filtered, dsNames]
  )

  const toggleFeat = (f: string) => {
    if (cFeats.includes(f)) {
      if (cFeats.length > 1) setCFeats(cFeats.filter((x) => x !== f))
    } else if (cFeats.length < 10) {
      setCFeats([...cFeats, f])
    }
  }

  const runCustom = async () => {
    setCMsg(null)
    if (cTrain === cTest) {
      setCMsg('Train and test datasets must be different.')
      return
    }
    try {
      const r = await api.runCustomAttack({ train_dataset: cTrain, test_dataset: cTest, features: cFeats })
      watchJob(r.job_id)
      setCMsg(`Custom attack job ${r.job_id} started (flipping ${cFeats.join(', ')}). View progress in sidebar.`)
    } catch (e: any) {
      setCMsg(`Error: ${e.message}`)
    }
  }

  if (loading) return <Spinner label="Loading shortcut-flip attack results..." />
  if (!data)
    return (
      <EmptyState
        title="No Shortcut-Flip Results Yet"
        description="Run the DBPD pipeline from the Dashboard to evaluate evasion robustness on baseline vs. de-biased models."
      />
    )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold">Shortcut-Flip Adversarial Robustness Test</h2>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Replacing attacker-controllable URL features on test phishing URLs with benign training-set medians to test reliance on fragile shortcuts.
          </p>
        </div>
        <a href={csvUrl('shortcut_flip_attack.csv')} className="btn-secondary text-xs">
          <Download className="h-3.5 w-3.5" /> Download Attack CSV
        </a>
      </div>

      {/* Big Headline Callout Card */}
      {avgBase !== null && avgDeb !== null && avgDrop !== null && (
        <div
          className={`relative overflow-hidden rounded-2xl border p-6 shadow-md ${
            avgDrop >= 0
              ? 'border-emerald-500/40 bg-gradient-to-r from-emerald-950/90 via-slate-900 to-slate-900 text-white'
              : 'border-amber-500/40 bg-gradient-to-r from-amber-950/90 via-slate-900 to-slate-900 text-white'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <p className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-emerald-300">
                <ShieldCheck className="h-4 w-4" /> Headline Robustness Comparison ({mode} attack · flip {k} features ·{' '}
                {models.find((m) => m.key === model)?.name || model})
              </p>
              <h3 className="mt-2 text-2xl font-extrabold sm:text-3xl">
                {avgDrop >= 0
                  ? `De-biased model reduces evasion from ${(avgBase * 100).toFixed(1)}% to ${(avgDeb * 100).toFixed(1)}%`
                  : `Evasion changed from ${(avgBase * 100).toFixed(1)}% (baseline) to ${(avgDeb * 100).toFixed(1)}% (de-biased)`}
              </h3>
              <p className="mt-1.5 text-sm text-slate-300">
                Mean evasion delta across {filtered.length} unseen dataset pairs:{' '}
                <strong className={avgDrop >= 0 ? 'text-emerald-400' : 'text-amber-300'}>
                  {avgDrop >= 0 ? '−' : '+'}
                  {Math.abs(avgDrop * 100).toFixed(1)} percentage points
                </strong>
                .
              </p>
            </div>
            <div className="flex gap-4 font-mono">
              <div className="rounded-xl bg-rose-500/20 px-4 py-3 text-center ring-1 ring-rose-500/40">
                <p className="text-[11px] text-rose-200">Baseline Evasion</p>
                <p className="text-2xl font-bold text-rose-300">{fmtPct(avgBase)}</p>
              </div>
              <div className="rounded-xl bg-emerald-500/20 px-4 py-3 text-center ring-1 ring-emerald-500/40">
                <p className="text-[11px] text-emerald-200">De-Biased Evasion</p>
                <p className="text-2xl font-bold text-emerald-300">{fmtPct(avgDeb)}</p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Filter Controls */}
      <div className="card flex flex-wrap items-center gap-4 p-4 text-xs">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-slate-500">Attack Mode:</span>
          {(['fixed', 'adaptive'] as const).map((m) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={`rounded-lg px-3 py-1.5 font-semibold capitalize transition ${
                mode === m ? 'bg-indigo-600 text-white' : 'border border-slate-300 dark:border-slate-700'
              }`}
            >
              {m}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <span className="font-semibold text-slate-500">Features Flipped (k):</span>
          {ks.map((v) => (
            <button
              key={v}
              onClick={() => setK(v)}
              className={`rounded-lg px-3 py-1.5 font-mono font-semibold transition ${
                k === v ? 'bg-cyan-600 text-white' : 'border border-slate-300 dark:border-slate-700'
              }`}
            >
              k={v}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <span className="font-semibold text-slate-500">Classifier:</span>
          <select
            value={model}
            onChange={(e) => setModel(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
          >
            {models.map((m) => (
              <option key={m.key} value={m.key}>
                {m.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Bar Chart */}
      <div className="card p-5">
        <h3 className="mb-4 text-sm font-semibold">
          Baseline vs. De-Biased Evasion Rate (%) per Cross-Dataset Pair (Lower is Better)
        </h3>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
              <XAxis dataKey="pair" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }} />
              <Legend />
              <Bar dataKey="Baseline Evasion %" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              <Bar dataKey="De-Biased Evasion %" fill="#10b981" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Evasion Details Table */}
      <div className="card overflow-hidden">
        <div className="card-header">
          <h3 className="text-sm font-semibold">Per-Pair Detection &amp; Evasion Breakdown</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900/60">
              <tr>
                <th className="px-4 py-3">Train → Test</th>
                <th className="px-3 py-3">Samples</th>
                <th className="px-3 py-3">Orig Det (Base / Deb)</th>
                <th className="px-3 py-3">Baseline Evasion</th>
                <th className="px-3 py-3">De-Biased Evasion</th>
                <th className="px-3 py-3">Evasion Drop</th>
                <th className="px-4 py-3">Flipped Features</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {filtered.map((r, i) => (
                <tr key={i}>
                  <td className="px-4 py-2.5 font-medium">
                    {dsNames[r.train] || r.train} → {dsNames[r.test] || r.test}
                  </td>
                  <td className="px-3 py-2.5 font-mono">{fmtNum(r.n_phishing)}</td>
                  <td className="px-3 py-2.5 font-mono">
                    {fmtPct(r.baseline_original_detection)} / {fmtPct(r.debiased_original_detection)}
                  </td>
                  <td className="px-3 py-2.5 font-mono font-bold text-rose-500">{fmtPct(r.baseline_evasion)}</td>
                  <td className="px-3 py-2.5 font-mono font-bold text-emerald-500">{fmtPct(r.debiased_evasion)}</td>
                  <td className="px-3 py-2.5 font-mono font-bold">
                    <span className={r.evasion_drop >= 0 ? 'text-emerald-500' : 'text-amber-500'}>
                      {r.evasion_drop >= 0 ? '−' : '+'}
                      {Math.abs(r.evasion_drop * 100).toFixed(1)} pp
                    </span>
                  </td>
                  <td className="max-w-xs truncate px-4 py-2.5 font-mono text-[11px] text-slate-500" title={r.flipped_features_baseline}>
                    {r.flipped_features_baseline.replace(/\|/g, ', ')}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Threat Model + Custom Interactive Attack Runner */}
      <div className="grid gap-6 lg:grid-cols-2">
        <Banner tone="info" title="Documented Threat Model & Constraints">
          <p className="text-xs leading-relaxed">{data.threat_model}</p>
        </Banner>

        <div className="card p-5">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-rose-500" />
            <h3 className="text-sm font-semibold">Custom Shortcut-Flip Experiment</h3>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
            <label>
              <span className="font-semibold">Train Dataset</span>
              <select
                value={cTrain}
                onChange={(e) => setCTrain(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
              >
                {dsKeys.map((dk) => (
                  <option key={dk} value={dk}>
                    {dsNames[dk]}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span className="font-semibold">Test Dataset</span>
              <select
                value={cTest}
                onChange={(e) => setCTest(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
              >
                {dsKeys.map((dk) => (
                  <option key={dk} value={dk}>
                    {dsNames[dk]}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <p className="mt-3 text-xs font-semibold">Select Features to Flip ({cFeats.length}):</p>
          <div className="mt-1.5 flex flex-wrap gap-1.5">
            {CONTROLLABLE_CHOICES.map((f) => (
              <button
                key={f}
                onClick={() => toggleFeat(f)}
                className={`rounded-md px-2 py-1 font-mono text-[11px] transition ${
                  cFeats.includes(f)
                    ? 'bg-rose-600 text-white'
                    : 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
                }`}
              >
                {f}
              </button>
            ))}
          </div>
          <button onClick={runCustom} disabled={running} className="btn-primary mt-4 text-xs">
            <Play className="h-3.5 w-3.5" /> Run Custom Flip Test
          </button>
          {cMsg && <p className="mt-2 text-xs text-cyan-500">{cMsg}</p>}
        </div>
      </div>
    </div>
  )
}
