import React, { useEffect, useState } from 'react'
import { AlertTriangle, CheckCircle2, Search, ShieldAlert, ShieldCheck, Sparkles } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Banner, Spinner, fmtPct } from '../components/Ui'
import { useJob } from '../hooks/useJob'
import { api, plotUrl } from '../services/api'
import { PredictResponse } from '../types/dbpd'

const EXAMPLES = [
  { label: 'Legit (Wikipedia)', url: 'https://www.wikipedia.org/wiki/Phishing' },
  { label: 'Legit (GitHub)', url: 'https://github.com/scikit-learn/scikit-learn' },
  { label: 'Phish-style (Verify)', url: 'http://secure-login-verify-account-8421.com/update/bank/confirm?id=99182&session=a8f91e' },
  { label: 'Phish-style (IP/Sub)', url: 'http://192.168.45.12/paypal-webscr/signin/password.php?token=7721' },
]

export function PredictShapPage() {
  const { version } = useJob()
  const [url, setUrl] = useState(EXAMPLES[2].url)
  const [modelKey, setModelKey] = useState('rf')
  const [pred, setPred] = useState<PredictResponse | null>(null)
  const [predLoading, setPredLoading] = useState(false)
  const [predErr, setPredErr] = useState<string | null>(null)
  const [shapData, setShapData] = useState<any>(null)
  const [shapLoading, setShapLoading] = useState(true)

  useEffect(() => {
    setShapLoading(true)
    api
      .shap()
      .then(setShapData)
      .catch(() => setShapData(null))
      .finally(() => setShapLoading(false))
  }, [version])

  const handlePredict = async (targetUrl?: string) => {
    const u = (targetUrl ?? url).trim()
    if (!u) return
    setPredLoading(true)
    setPredErr(null)
    try {
      const res = await api.predict(u, modelKey)
      setPred(res)
    } catch (e: any) {
      setPredErr(e.message)
      setPred(null)
    } finally {
      setPredLoading(false)
    }
  }

  const contribData = (pred?.top_contributions || []).map((c) => ({
    feature: c.feature,
    contribution: Number(c.contribution.toFixed(4)),
    value: c.value,
  }))

  const shapComp = (shapData?.comparison || []).slice(0, 15).map((r: any) => ({
    feature: r.feature,
    Baseline: Number((r.baseline_share * 100).toFixed(2)),
    'De-Biased': Number((r.debiased_share * 100).toFixed(2)),
    verdict: r.verdict,
  }))

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold">Live URL Predictor &amp; SHAP Explainability</h2>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          URLs are parsed purely lexically (never visited or fetched). Compare de-biased vs. baseline predictions and inspect global SHAP attributions.
        </p>
      </div>

      {/* Live Predictor Card */}
      <div className="card p-6">
        <h3 className="text-sm font-semibold">Try It — Live URL Phishing Prediction</h3>
        <div className="mt-3 flex flex-col gap-2.5 sm:flex-row">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-3 h-4 w-4 text-slate-400" />
            <input
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handlePredict()}
              placeholder="Paste any URL (e.g. https://example.com/login)..."
              className="w-full rounded-lg border border-slate-300 bg-white py-2.5 pl-9 pr-3 font-mono text-sm dark:border-slate-700 dark:bg-slate-950"
            />
          </div>
          <select
            value={modelKey}
            onChange={(e) => setModelKey(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2.5 text-xs font-medium dark:border-slate-700 dark:bg-slate-900"
          >
            <option value="rf">Random Forest</option>
            <option value="lgbm">LightGBM</option>
            <option value="xgb">XGBoost</option>
            <option value="logreg">Logistic Regression</option>
            <option value="mlp">MLP (64→32)</option>
          </select>
          <button onClick={() => handlePredict()} disabled={predLoading} className="btn-primary px-6">
            <Sparkles className="h-4 w-4" /> {predLoading ? 'Analyzing...' : 'Predict'}
          </button>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
          <span className="text-slate-500">Examples:</span>
          {EXAMPLES.map((ex) => (
            <button
              key={ex.label}
              onClick={() => {
                setUrl(ex.url)
                handlePredict(ex.url)
              }}
              className="rounded-md bg-slate-100 px-2.5 py-1 text-slate-700 transition hover:bg-indigo-500/15 hover:text-indigo-500 dark:bg-slate-800 dark:text-slate-300"
            >
              {ex.label}
            </button>
          ))}
        </div>

        {predErr && (
          <div className="mt-4">
            <Banner tone="danger">{predErr}</Banner>
          </div>
        )}

        {pred && (
          <div className="mt-6 space-y-5 border-t border-slate-200 pt-5 dark:border-slate-800">
            <div className="grid gap-4 lg:grid-cols-3">
              <div
                className={`rounded-xl border p-5 ${
                  pred.prediction === 'phishing'
                    ? 'border-rose-500/40 bg-rose-500/10'
                    : 'border-emerald-500/40 bg-emerald-500/10'
                }`}
              >
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-300">
                  De-Biased Verdict ({pred.model})
                </p>
                <div className="mt-2 flex items-center gap-2.5">
                  {pred.prediction === 'phishing' ? (
                    <ShieldAlert className="h-8 w-8 text-rose-500" />
                  ) : (
                    <ShieldCheck className="h-8 w-8 text-emerald-500" />
                  )}
                  <div>
                    <p
                      className={`text-2xl font-extrabold uppercase ${
                        pred.prediction === 'phishing' ? 'text-rose-500' : 'text-emerald-500'
                      }`}
                    >
                      {pred.prediction}
                    </p>
                    <p className="font-mono text-xs text-slate-600 dark:text-slate-300">
                      Confidence: <strong>{fmtPct(pred.confidence)}</strong> (P(phish) ={' '}
                      {fmtPct(pred.phishing_probability)})
                    </p>
                  </div>
                </div>
                <p className="mt-3 text-[11px] text-slate-500 dark:text-slate-400">
                  Uses {pred.n_features_used} stable features · Explanation: {pred.explanation_method}
                </p>
              </div>

              <div className="rounded-xl border border-slate-200 p-5 dark:border-slate-800">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Baseline Model Comparison
                </p>
                <p className="mt-2 text-lg font-bold uppercase">
                  <span
                    className={
                      pred.baseline_model.prediction === 'phishing' ? 'text-rose-500' : 'text-emerald-500'
                    }
                  >
                    {pred.baseline_model.prediction}
                  </span>
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500">
                  P(phishing): {fmtPct(pred.baseline_model.phishing_probability)} · Uses{' '}
                  {pred.baseline_model.n_features_used} features (including shortcuts)
                </p>
                <p className="mt-3 text-[11px] text-slate-500">{pred.note}</p>
              </div>

              <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
                <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Top 5 Feature Contributions
                </p>
                <div className="h-36">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={contribData} layout="vertical" margin={{ left: 10, right: 12 }}>
                      <XAxis type="number" hide />
                      <YAxis type="category" dataKey="feature" width={115} tick={{ fontSize: 10 }} />
                      <ReferenceLine x={0} stroke="#64748b" />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }} />
                      <Bar dataKey="contribution" radius={[3, 3, 3, 3]}>
                        {contribData.map((entry, idx) => (
                          <Cell key={idx} fill={entry.contribution >= 0 ? '#f43f5e' : '#10b981'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[10px] text-slate-500">Red (+) pushes toward Phishing · Green (−) pushes toward Benign</p>
              </div>
            </div>

            {/* Extracted Features Table */}
            <div>
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
                Extracted Lexical URL Features ({pred.features.length})
              </h4>
              <div className="grid max-h-56 grid-cols-2 gap-1.5 overflow-y-auto rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800 sm:grid-cols-3 lg:grid-cols-4">
                {pred.features.map((f) => (
                  <div
                    key={f.feature}
                    className={`flex items-center justify-between rounded px-2.5 py-1.5 ${
                      f.used_by_debiased_model
                        ? 'bg-emerald-500/10 text-slate-800 dark:text-slate-100'
                        : 'bg-slate-100 text-slate-500 line-through decoration-rose-400/70 dark:bg-slate-800/50'
                    }`}
                    title={f.used_by_debiased_model ? 'Stable feature used by de-biased model' : 'Shortcut ignored by de-biased model'}
                  >
                    <span className="truncate font-medium">{f.feature}</span>
                    <span className="ml-2 font-mono">{Number.isInteger(f.value) ? f.value : f.value.toFixed(3)}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Global SHAP Explainability Section */}
      {shapLoading ? (
        <Spinner label="Loading global SHAP analysis..." />
      ) : !shapData?.available ? (
        <Banner tone="info" title="Global SHAP Explainability">
          {shapData?.reason || 'Run the pipeline with SHAP enabled to inspect global feature attribution plots.'}
        </Banner>
      ) : (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="card p-5">
              <div className="flex items-center gap-2 text-rose-500">
                <AlertTriangle className="h-4 w-4" />
                <p className="text-xs font-semibold uppercase">Baseline Model Reliance on Shortcut Features</p>
              </div>
              <p className="mt-2 font-mono text-3xl font-bold">
                {shapData.models?.baseline?.shortcut_reliance_pct?.toFixed(1)}%
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Share of total mean |SHAP| mass attributed to features flagged as SHORTCUT ({shapData.dataset},{' '}
                {shapData.n_samples} rows).
              </p>
            </div>
            <div className="card p-5">
              <div className="flex items-center gap-2 text-emerald-500">
                <CheckCircle2 className="h-4 w-4" />
                <p className="text-xs font-semibold uppercase">De-Biased Model Reliance on Shortcut Features</p>
              </div>
              <p className="mt-2 font-mono text-3xl font-bold text-emerald-500">
                {shapData.models?.debiased?.shortcut_reliance_pct?.toFixed(1)}%
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Masked shortcut features receive 0% attribution in the de-biased classifier. SHAP is supporting evidence, not proof of zero bias.
              </p>
            </div>
          </div>

          <div className="card p-5">
            <h3 className="mb-3 text-sm font-semibold">Global SHAP Importance Share: Baseline vs. De-Biased (Top 15)</h3>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shapComp} layout="vertical" margin={{ left: 25, right: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={145} tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }} />
                  <Legend />
                  <Bar dataKey="Baseline" fill="#f43f5e" radius={[0, 3, 3, 0]} />
                  <Bar dataKey="De-Biased" fill="#10b981" radius={[0, 3, 3, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="card overflow-hidden p-4">
              <h3 className="mb-3 text-sm font-semibold">Baseline RF — SHAP Beeswarm Summary</h3>
              <img
                src={`${plotUrl('shap_summary.png')}?v=${version}`}
                alt="SHAP Summary Baseline"
                className="w-full rounded-lg bg-white p-2"
              />
            </div>
            <div className="card overflow-hidden p-4">
              <h3 className="mb-3 text-sm font-semibold">De-Biased RF — SHAP Beeswarm Summary</h3>
              <img
                src={`${plotUrl('shap_summary_debiased.png')}?v=${version}`}
                alt="SHAP Summary De-biased"
                className="w-full rounded-lg bg-white p-2"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
