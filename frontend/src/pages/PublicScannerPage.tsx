import React, { useState } from 'react'
import {
  ChevronDown,
  ChevronUp,
  EyeOff,
  Layers,
  Loader2,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Banner, fmtPct } from '../components/Ui'
import { api } from '../services/api'
import { PredictResponse } from '../types/dbpd'

const SAMPLE_URLS = [
  { label: 'Wikipedia (Safe)', url: 'https://www.wikipedia.org/wiki/Phishing' },
  { label: 'GitHub Repo (Safe)', url: 'https://github.com/scikit-learn/scikit-learn' },
  {
    label: 'Bank Login Lure (Phishing)',
    url: 'http://secure-login-verify-account-8421.com/update/bank/confirm?id=99182&session=a8f91e',
  },
  {
    label: 'IP PayPal Lure (Phishing)',
    url: 'http://192.168.45.12/paypal-webscr/signin/password.php?token=7721',
  },
]

const FRIENDLY_NAMES: Record<string, string> = {
  HasWWW: 'Standard "www." host prefix',
  DegitRatioInURL: 'Proportion of digits in the URL',
  NoOfDegitsInURL: 'Total number of digits in the URL',
  URLLength: 'Overall URL character length',
  URLEntropy: 'URL character randomness (entropy)',
  NoOfLettersInURL: 'Number of alphabetic characters',
  NoOfHyphensInURL: 'Hyphens ("-") used in the URL',
  PathLength: 'Length of the URL path',
  HyphensInHost: 'Hyphens inside the domain name',
  AvgPathSegmentLength: 'Average length of path segments',
  PathDepth: 'Number of nested path folders',
  DigitsInHost: 'Digits embedded inside the hostname',
  NoOfOtherSpecialCharsInURL: 'Special symbols in the URL',
  HostEntropy: 'Hostname character randomness',
  LongestTokenLength: 'Longest continuous token in URL',
  DomainLength: 'Registrable domain length',
  NoOfSlashesInURL: 'Number of "/" separators',
  HostnameLength: 'Total hostname length',
  SpacialCharRatioInURL: 'Ratio of special characters',
  NoOfQMarkInURL: 'Query string markers ("?")',
  QueryLength: 'Length of URL query parameters',
  NoOfParams: 'Number of query parameters',
  NoOfEqualsInURL: 'Key-value "=" assignments',
  SuspiciousKeywordCount: 'Credential / banking lure keywords',
  NoOfUnderscoresInURL: 'Underscores ("_") in the URL',
  TLDLength: 'Top-level domain extension length',
}

export function PublicScannerPage() {
  const [url, setUrl] = useState('')
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showTech, setShowTech] = useState(false)

  const checkUrl = async (target?: string) => {
    const u = (target ?? url).trim()
    if (!u) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.predict(u, 'rf')
      setResult(res)
    } catch (e: any) {
      setError(e.message || 'Could not analyze URL.')
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  const contribChart = (result?.top_contributions || []).map((c) => ({
    label: FRIENDLY_NAMES[c.feature] || c.feature,
    feature: c.feature,
    contribution: Number(c.contribution.toFixed(4)),
    value: c.value,
  }))

  const prob = result?.phishing_probability ?? 0
  const tier: 'phishing' | 'suspicious' | 'safe' =
    prob >= 0.65 ? 'phishing' : prob >= 0.45 ? 'suspicious' : 'safe'
  const isPhishing = tier === 'phishing'
  const isSuspicious = tier === 'suspicious'

  return (
    <div className="space-y-8">
      {/* Hero Scanner Box */}
      <section className="relative overflow-hidden rounded-3xl border border-indigo-500/30 bg-gradient-to-br from-slate-900 via-indigo-950/90 to-slate-900 px-6 py-10 text-white shadow-xl sm:px-10 sm:py-12">
        <div className="mx-auto max-w-3xl text-center">
          <div className="inline-flex items-center gap-2 rounded-full bg-cyan-500/15 px-4 py-1.5 text-xs font-semibold text-cyan-300 ring-1 ring-cyan-400/30">
            <ShieldCheck className="h-4 w-4" /> De-Biased AI · Trained Across 3 Independent Phishing Datasets
          </div>
          <h1 className="mt-4 text-3xl font-extrabold tracking-tight sm:text-4xl">
            Verify Any Link Before You Click
          </h1>
          <p className="mt-3 text-base text-slate-300">
            Paste a URL below to inspect it instantly. VerifyURL ignores brittle dataset shortcuts and evaluates only
            cross-dataset stable URL signals — completely offline.
          </p>

          <form
            onSubmit={(e) => {
              e.preventDefault()
              checkUrl()
            }}
            className="mt-7 flex flex-col gap-3 sm:flex-row"
          >
            <div className="relative flex-1">
              <Search className="absolute left-4 top-3.5 h-5 w-5 text-slate-400" />
              <input
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                placeholder="Paste a suspicious or legitimate URL (e.g. https://example.com/login)..."
                className="w-full rounded-xl border border-slate-700 bg-slate-950/90 py-3.5 pl-12 pr-4 font-mono text-sm text-white placeholder-slate-400 focus:border-cyan-400 focus:outline-none focus:ring-2 focus:ring-cyan-400/30"
              />
            </div>
            <button
              type="submit"
              disabled={loading || !url.trim()}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-cyan-500 px-7 py-3.5 text-base font-semibold text-white shadow-lg shadow-indigo-500/30 transition hover:from-indigo-400 hover:to-cyan-400 disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-5 w-5 animate-spin" /> : <Sparkles className="h-5 w-5" />}
              {loading ? 'Checking...' : 'Verify URL'}
            </button>
          </form>

          <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-xs">
            <span className="text-slate-400">Try a sample:</span>
            {SAMPLE_URLS.map((s) => (
              <button
                key={s.label}
                type="button"
                onClick={() => {
                  setUrl(s.url)
                  checkUrl(s.url)
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-800/70 px-3 py-1.5 text-slate-200 transition hover:border-cyan-400/60 hover:text-white"
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {error && <Banner tone="danger" title="Could Not Analyze URL">{error}</Banner>}

      {/* Result Card */}
      {result && (
        <section className="card overflow-hidden">
          <div
            className={`flex flex-col justify-between gap-4 border-b px-6 py-6 sm:flex-row sm:items-center ${
              isPhishing
                ? 'border-rose-500/30 bg-rose-500/10'
                : isSuspicious
                  ? 'border-amber-500/30 bg-amber-500/10'
                  : 'border-emerald-500/30 bg-emerald-500/10'
            }`}
          >
            <div className="flex items-center gap-4">
              <div
                className={`flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl ${
                  isPhishing
                    ? 'bg-rose-500/20 text-rose-500'
                    : isSuspicious
                      ? 'bg-amber-500/20 text-amber-500'
                      : 'bg-emerald-500/20 text-emerald-500'
                }`}
              >
                {isPhishing || isSuspicious ? <ShieldAlert className="h-8 w-8" /> : <ShieldCheck className="h-8 w-8" />}
              </div>
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-300">
                  VerifyURL Security Verdict
                </p>
                <h2
                  className={`mt-0.5 text-2xl font-extrabold sm:text-3xl ${
                    isPhishing
                      ? 'text-rose-600 dark:text-rose-400'
                      : isSuspicious
                        ? 'text-amber-600 dark:text-amber-400'
                        : 'text-emerald-600 dark:text-emerald-400'
                  }`}
                >
                  {isPhishing
                    ? 'PHISHING DETECTED'
                    : isSuspicious
                      ? 'SUSPICIOUS — REVIEW CAREFULLY'
                      : 'LIKELY SAFE (BENIGN)'}
                </h2>
                <p className="mt-1 break-all font-mono text-xs text-slate-600 dark:text-slate-300">{result.url}</p>
              </div>
            </div>

            <div className="min-w-[200px] rounded-xl bg-white/80 p-4 dark:bg-slate-900/80">
              <div className="flex items-baseline justify-between text-sm">
                <span className="font-medium text-slate-600 dark:text-slate-300">Phishing Risk</span>
                <span className="font-mono text-xl font-bold">{fmtPct(prob)}</span>
              </div>
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className={`h-full rounded-full ${
                    isPhishing ? 'bg-rose-500' : isSuspicious ? 'bg-amber-500' : 'bg-emerald-500'
                  }`}
                  style={{ width: `${Math.round(prob * 100)}%` }}
                />
              </div>
              <p className="mt-2 text-xs text-slate-500">
                {isSuspicious
                  ? 'Borderline lexical pattern — verify domain before entering credentials.'
                  : `Confidence: ${fmtPct(result.confidence)}`}
              </p>
            </div>
          </div>

          {/* Plain-English Reasons + SHAP Bars */}
          <div className="grid gap-6 p-6 lg:grid-cols-2">
            <div>
              <h3 className="text-base font-bold">Why VerifyURL Reached This Verdict</h3>
              <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
                Top URL signals driving this prediction (via {result.explanation_method}):
              </p>
              <ul className="mt-4 space-y-2.5">
                {result.top_contributions.map((c) => {
                  const pushesPhish = c.contribution >= 0
                  return (
                    <li
                      key={c.feature}
                      className="flex items-start justify-between gap-3 rounded-xl border border-slate-200/80 p-3.5 text-sm dark:border-slate-800"
                    >
                      <div>
                        <p className="font-semibold text-slate-800 dark:text-slate-100">
                          {FRIENDLY_NAMES[c.feature] || c.feature}
                        </p>
                        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{c.description}</p>
                      </div>
                      <span
                        className={`shrink-0 rounded-full px-2.5 py-1 text-xs font-semibold ${
                          pushesPhish
                            ? 'bg-rose-500/15 text-rose-600 dark:text-rose-400'
                            : 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
                        }`}
                      >
                        {pushesPhish ? 'Risk ↑' : 'Safe ↓'}
                      </span>
                    </li>
                  )
                })}
              </ul>
            </div>

            <div className="flex flex-col justify-between">
              <div>
                <h3 className="text-base font-bold">Signal Impact Breakdown</h3>
                <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
                  Red bars push risk toward phishing; green bars push toward safe.
                </p>
                <div className="mt-4 h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={contribChart} layout="vertical" margin={{ left: 12, right: 18 }}>
                      <XAxis type="number" tick={{ fontSize: 12 }} />
                      <YAxis type="category" dataKey="feature" width={145} tick={{ fontSize: 12 }} />
                      <ReferenceLine x={0} stroke="#64748b" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          border: '1px solid #334155',
                          borderRadius: 10,
                          color: '#f8fafc',
                          fontSize: 13,
                        }}
                      />
                      <Bar dataKey="contribution" name="SHAP Impact" radius={[4, 4, 4, 4]}>
                        {contribChart.map((entry, idx) => (
                          <Cell key={idx} fill={entry.contribution >= 0 ? '#f43f5e' : '#10b981'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="mt-4 rounded-xl bg-slate-100/80 p-3.5 text-xs text-slate-600 dark:bg-slate-800/60 dark:text-slate-300">
                <strong>Advisory:</strong> {result.note}
              </div>
            </div>
          </div>

          {/* Optional Technical Accordion (Hidden by default for clean user UX) */}
          <div className="border-t border-slate-200 px-6 py-4 dark:border-slate-800">
            <button
              type="button"
              onClick={() => setShowTech((v) => !v)}
              className="inline-flex items-center gap-2 text-sm font-medium text-indigo-600 hover:underline dark:text-cyan-400"
            >
              {showTech ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
              {showTech ? 'Hide Technical Details' : `Show Technical Details (${result.n_features_used} stable URL features)`}
            </button>

            {showTech && (
              <div className="mt-4 space-y-4">
                <p className="text-sm text-slate-600 dark:text-slate-300">
                  De-biased <strong>{result.model}</strong> used <strong>{result.n_features_used}</strong> stable
                  features (ignoring dataset-specific shortcuts). For comparison, an un-debiased baseline model scored
                  this URL at <strong>{fmtPct(result.baseline_model.phishing_probability)}</strong> phishing risk (
                  {result.baseline_model.prediction.toUpperCase()}).
                </p>
                <div className="grid max-h-60 grid-cols-2 gap-2 overflow-y-auto rounded-xl border border-slate-200 p-3 text-xs dark:border-slate-800 sm:grid-cols-3 lg:grid-cols-4">
                  {result.features.map((f) => (
                    <div
                      key={f.feature}
                      className={`flex items-center justify-between rounded-lg px-2.5 py-2 ${
                        f.used_by_debiased_model
                          ? 'bg-emerald-500/10 text-slate-800 dark:text-slate-100'
                          : 'bg-slate-100 text-slate-400 line-through dark:bg-slate-800/50'
                      }`}
                    >
                      <span className="truncate font-medium">{f.feature}</span>
                      <span className="ml-2 font-mono">{Number.isInteger(f.value) ? f.value : f.value.toFixed(3)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {/* Clean Trust Pillars */}
      <section className="grid gap-5 md:grid-cols-3">
        <div className="card p-6">
          <div className="inline-flex rounded-xl bg-indigo-500/15 p-3 text-indigo-500">
            <Layers className="h-6 w-6" />
          </div>
          <h3 className="mt-4 text-base font-bold">De-Biased Across 3 Datasets</h3>
          <p className="mt-1.5 text-sm text-slate-500 dark:text-slate-400">
            Validated across PhiUSIIL, URL-Phish, and PhishOFE (446,000+ unique URLs) to filter out fragile dataset
            shortcuts like protocol or prefix artefacts.
          </p>
        </div>

        <div className="card p-6">
          <div className="inline-flex rounded-xl bg-emerald-500/15 p-3 text-emerald-500">
            <EyeOff className="h-6 w-6" />
          </div>
          <h3 className="mt-4 text-base font-bold">100% Offline &amp; Safe</h3>
          <p className="mt-1.5 text-sm text-slate-500 dark:text-slate-400">
            VerifyURL inspects lexical and structural URL patterns locally. It never opens, crawls, or sends network
            requests to the link you submit.
          </p>
        </div>

        <div className="card p-6">
          <div className="inline-flex rounded-xl bg-cyan-500/15 p-3 text-cyan-500">
            <Sparkles className="h-6 w-6" />
          </div>
          <h3 className="mt-4 text-base font-bold">Explainable Verdicts</h3>
          <p className="mt-1.5 text-sm text-slate-500 dark:text-slate-400">
            Every scan explains which URL characteristics raised or lowered the phishing risk score using real TreeSHAP
            feature attributions.
          </p>
        </div>
      </section>
    </div>
  )
}
