import React, { useEffect, useMemo, useState } from 'react'
import { CheckCircle2, Database, FileText, ShieldAlert, ShieldCheck } from 'lucide-react'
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
import { KpiCard, Spinner, fmtNum, fmtPct } from '../components/Ui'
import { api } from '../services/api'

export function PublicInsightsPage() {
  const [summary, setSummary] = useState<any>(null)
  const [cross, setCross] = useState<any>(null)
  const [attack, setAttack] = useState<any>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([
      api.summary().catch(() => null),
      api.crossDataset().catch(() => null),
      api.shortcutAttack().catch(() => null),
    ]).then(([s, c, a]) => {
      setSummary(s)
      setCross(c)
      setAttack(a)
      setLoading(false)
    })
  }, [])

  const aucChart = useMemo(() => {
    if (!cross?.rows) return []
    const rows = cross.rows.filter((r: any) => r.scenario === 'cross_dataset')
    const byModel: Record<string, any> = {}
    for (const r of rows) {
      if (!byModel[r.model_name]) byModel[r.model_name] = { name: r.model_name, bSum: 0, bN: 0, dSum: 0, dN: 0 }
      if (r.tag === 'baseline' && r.roc_auc != null) {
        byModel[r.model_name].bSum += r.roc_auc
        byModel[r.model_name].bN += 1
      } else if (r.tag === 'debiased' && r.roc_auc != null) {
        byModel[r.model_name].dSum += r.roc_auc
        byModel[r.model_name].dN += 1
      }
    }
    return Object.values(byModel).map((m: any) => ({
      model: m.name,
      'Baseline ROC-AUC': m.bN ? Number(((m.bSum / m.bN) * 100).toFixed(1)) : 0,
      'De-Biased ROC-AUC': m.dN ? Number(((m.dSum / m.dN) * 100).toFixed(1)) : 0,
    }))
  }, [cross])

  const evasionChart = useMemo(() => {
    if (!attack?.rows) return []
    const ds = attack.datasets || {}
    const rows = attack.rows.filter((r: any) => r.attack_mode === 'fixed' && r.model === 'rf' && r.k === 5)
    return rows.map((r: any) => ({
      pair: `${ds[r.train] || r.train} → ${ds[r.test] || r.test}`,
      'Baseline Evasion': Number((r.baseline_evasion * 100).toFixed(1)),
      'De-Biased Evasion': Number((r.debiased_evasion * 100).toFixed(1)),
    }))
  }, [attack])

  if (loading) return <Spinner label="Loading VerifyURL research overview..." />

  const hl = summary?.headline
  const atk5 = summary?.attack_headline?.fixed?.['5']

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold sm:text-3xl">How VerifyURL Eliminates Shortcut Learning</h1>
          <p className="mt-1.5 max-w-2xl text-sm text-slate-500 dark:text-slate-400">
            Standard phishing classifiers score 99% on their own dataset but struggle on unseen URLs. VerifyURL uses a
            Feature Stability Score (FSS) to keep only signals that generalize across independent datasets.
          </p>
        </div>
        <a href="/api/reports/pdf" className="btn-primary">
          <FileText className="h-4 w-4" /> Download PDF Research Summary
        </a>
      </div>

      {/* High-Level Read-Only KPIs */}
      {summary?.ready && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <KpiCard
            label="Clean URLs Audited"
            value={fmtNum(summary.totals?.urls_processed)}
            sub="Across PhiUSIIL, URL-Phish & PhishOFE"
            icon={<Database className="h-5 w-5" />}
            accent="indigo"
          />
          <KpiCard
            label="Stable Signals Kept"
            value={`${summary.fss?.n_stable} / ${summary.n_features}`}
            sub={`${summary.fss?.n_shortcut} unstable shortcuts filtered out`}
            icon={<CheckCircle2 className="h-5 w-5" />}
            accent="emerald"
          />
          <KpiCard
            label="Cross-Dataset ROC-AUC"
            value={fmtPct(hl?.cross_dataset_auc_debiased)}
            sub={`Up from ${fmtPct(hl?.cross_dataset_auc_baseline)} baseline`}
            icon={<ShieldCheck className="h-5 w-5" />}
            accent="cyan"
          />
          <KpiCard
            label="Attack Evasion Drop (k=5)"
            value={atk5 ? `−${(atk5.evasion_drop * 100).toFixed(1)} pp` : '—'}
            sub={atk5 ? `${fmtPct(atk5.baseline_evasion)} → ${fmtPct(atk5.debiased_evasion)} evasion` : ''}
            icon={<ShieldAlert className="h-5 w-5" />}
            accent="rose"
          />
        </div>
      )}

      {/* Read-only Charts */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card p-6">
          <h2 className="text-base font-bold">Cross-Dataset ROC-AUC Across 5 Classifier Families</h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Mean ROC-AUC on unseen datasets (6 directed transfer pairs, zero overlapping URLs).
          </p>
          <div className="mt-5 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={aucChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis dataKey="model" tick={{ fontSize: 12 }} />
                <YAxis domain={[70, 100]} unit="%" tick={{ fontSize: 12 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, color: '#f8fafc' }}
                />
                <Legend />
                <Bar dataKey="Baseline ROC-AUC" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="De-Biased ROC-AUC" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card p-6">
          <h2 className="text-base font-bold">Adversarial Shortcut-Flip Evasion (Lower is Better)</h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Phishing evasion rate when an attacker masks 5 controllable URL features to look benign.
          </p>
          <div className="mt-5 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={evasionChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                <XAxis dataKey="pair" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, color: '#f8fafc' }}
                />
                <Legend />
                <Bar dataKey="Baseline Evasion" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="De-Biased Evasion" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Concise About & Limitations */}
      <div className="card space-y-4 p-6">
        <h2 className="text-lg font-bold">About VerifyURL</h2>
        <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          <strong>VerifyURL</strong> is a final-year Machine Learning research project by{' '}
          <strong>M. Zohaib (FA23-BSE-048)</strong> and <strong>Abdul Rehman (FA23-BSE-021)</strong> addressing
          shortcut learning in URL-based phishing detection. Conventional detectors frequently latch onto collection
          artefacts (such as HTTPS prevalence or subdomain depth) whose correlation with phishing reverses across
          datasets — causing accuracy to plunge from <strong>{fmtPct(hl?.in_distribution_accuracy_baseline)}</strong>{' '}
          in-distribution to <strong>{fmtPct(hl?.cross_dataset_accuracy_baseline)}</strong> cross-dataset.
        </p>
        <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          By computing a mathematically defined <strong>Feature Stability Score (FSS)</strong> across PhiUSIIL,
          URL-Phish, and PhishOFE, VerifyURL filters unstable shortcuts, improves unseen-dataset ROC-AUC across
          classifier families, and reduces susceptibility to shortcut-flip evasion — while remaining strictly offline
          and explainable via TreeSHAP.
        </p>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          <strong>Limitations:</strong> Lexical URL analysis alone cannot detect compromised legitimate sites hosting
          phishing pages without page content or network telemetry; public benchmark datasets lack verified timestamps
          for temporal drift evaluation. Full experimental tables, EDA, and model training tools are available inside
          the password-protected Researcher Studio.
        </p>
      </div>
    </div>
  )
}
