import React, { useEffect, useState } from 'react'
import {
  CheckCircle2,
  Database,
  Download,
  ExternalLink,
  Eye,
  RefreshCw,
  Trash2,
  Upload,
  X,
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
import { Banner, Spinner, fmtNum } from '../components/Ui'
import { useJob } from '../hooks/useJob'
import { api, plotUrl } from '../services/api'
import { DatasetInfo } from '../types/dbpd'

const EDA_PLOTS = [
  { file: 'class_balance.png', title: 'Class Balance Across Datasets' },
  { file: 'feature_distributions.png', title: 'Feature Distributions by Class (Benign vs Phishing)' },
  { file: 'correlation_heatmap.png', title: 'Spearman Feature Correlation Matrix' },
  { file: 'scaling_effect.png', title: 'Feature Scaling Effect (Raw vs StandardScaler)' },
  { file: 'dataset_shift.png', title: 'Cross-Dataset Covariate Shift (Standardised Means)' },
]

export function DatasetsPage() {
  const { running, version, watchJob, refreshAll } = useJob()
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [quality, setQuality] = useState<any>(null)
  const [eda, setEda] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [msg, setMsg] = useState<{ tone: 'info' | 'success' | 'danger'; text: string } | null>(null)
  const [preview, setPreview] = useState<{ key: string; data: any } | null>(null)
  const [zoomPlot, setZoomPlot] = useState<string | null>(null)
  const [selectedHist, setSelectedHist] = useState('URLLength')
  const [selectedDsHist, setSelectedDsHist] = useState('phiusiil')
  const [mappingModal, setMappingModal] = useState<DatasetInfo | null>(null)
  const [mapForm, setMapForm] = useState({ url: '', label: '', phishing_value: '1', timestamp: '' })

  // Cleaning toggles
  const [cleanOpts, setCleanOpts] = useState({
    drop_missing: true,
    drop_invalid_urls: true,
    drop_duplicates: true,
    drop_conflicting: true,
  })

  const load = () => {
    setLoading(true)
    Promise.all([
      api.datasets().then((r) => r.datasets || []),
      api.preprocessingReport().catch(() => null),
      api.eda().catch(() => null),
    ]).then(([ds, q, e]) => {
      setDatasets(ds)
      setQuality(q)
      setEda(e)
      setLoading(false)
    })
  }

  useEffect(load, [version])

  const handleDownloadAll = async () => {
    setMsg(null)
    try {
      const r = await api.downloadDatasets(['phiusiil', 'urlphish', 'phishofe'])
      watchJob(r.job_id)
      setMsg({ tone: 'info', text: 'Downloading PhiUSIIL, URL-Phish, and PhishOFE from online direct URLs...' })
    } catch (e: any) {
      setMsg({ tone: 'danger', text: e.message })
    }
  }

  const handleClean = async () => {
    setMsg(null)
    try {
      const keys = datasets.filter((d) => d.downloaded).map((d) => d.key)
      const r = await api.cleanDatasets({ datasets: keys, ...cleanOpts })
      watchJob(r.job_id)
      setMsg({ tone: 'info', text: 'Cleaning datasets and extracting 39 URL-lexical features...' })
    } catch (e: any) {
      setMsg({ tone: 'danger', text: e.message })
    }
  }

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0]
    if (!f) return
    setMsg(null)
    try {
      const info = await api.uploadDataset(f)
      setMsg({ tone: 'success', text: `Uploaded "${info.display}" (${fmtNum(info.rows)} rows). Verify column mapping if needed.` })
      refreshAll()
    } catch (err: any) {
      setMsg({ tone: 'danger', text: err.message })
    }
    e.target.value = ''
  }

  const openPreview = async (key: string) => {
    try {
      const data = await api.datasetPreview(key, 12)
      setPreview({ key, data })
    } catch (e: any) {
      setMsg({ tone: 'danger', text: e.message })
    }
  }

  const saveMapping = async () => {
    if (!mappingModal) return
    try {
      await api.setMapping(mappingModal.key, {
        url: mapForm.url,
        label: mapForm.label,
        phishing_value: mapForm.phishing_value,
        timestamp: mapForm.timestamp || null,
      })
      setMappingModal(null)
      setMsg({ tone: 'success', text: 'Column mapping saved.' })
      refreshAll()
    } catch (e: any) {
      setMsg({ tone: 'danger', text: e.message })
    }
  }

  // Interactive histogram data
  const histData = React.useMemo(() => {
    const h = eda?.histograms?.find((x: any) => x.feature === selectedHist)
    const dsObj = h?.datasets?.[selectedDsHist]
    if (!h || !dsObj) return []
    return dsObj.benign.map((b: number, i: number) => ({
      bin: `${h.edges[i].toFixed(1)}`,
      Benign: Number((b * 100).toFixed(2)),
      Phishing: Number((dsObj.phishing[i] * 100).toFixed(2)),
    }))
  }, [eda, selectedHist, selectedDsHist])

  if (loading) return <Spinner label="Loading datasets & EDA..." />

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold">Datasets, Preprocessing &amp; EDA</h2>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Auto-downloaded from official direct links, cleaned without touching originals, plus full exploratory &amp; scaling analysis.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button onClick={handleDownloadAll} disabled={running} className="btn-secondary">
            <Download className="h-4 w-4" /> Sync Online Datasets
          </button>
          <label className="btn-primary cursor-pointer">
            <Upload className="h-4 w-4" /> Upload Dataset
            <input type="file" accept=".csv,.tsv,.parquet,.xlsx,.zip" className="hidden" onChange={handleUpload} />
          </label>
        </div>
      </div>

      {msg && <Banner tone={msg.tone}>{msg.text}</Banner>}

      {/* Dataset Cards */}
      <div className="grid gap-4 lg:grid-cols-3">
        {datasets.map((d) => (
          <div key={d.key} className="card flex flex-col justify-between p-5">
            <div>
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Database className="h-5 w-5 text-indigo-500" />
                  <h3 className="font-bold">{d.display}</h3>
                </div>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                    d.processed
                      ? 'bg-emerald-500/15 text-emerald-500'
                      : d.downloaded
                        ? 'bg-cyan-500/15 text-cyan-500'
                        : 'bg-slate-500/15 text-slate-400'
                  }`}
                >
                  {d.processed ? 'Cleaned & Ready' : d.downloaded ? 'Downloaded' : 'Not Downloaded'}
                </span>
              </div>

              <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">{d.notes}</p>
              {d.source_url && (
                <a
                  href={d.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="mt-2 inline-flex items-center gap-1 break-all font-mono text-[11px] text-indigo-500 hover:underline"
                >
                  <ExternalLink className="h-3 w-3 shrink-0" /> {d.source_url.slice(0, 56)}…
                </a>
              )}

              <div className="mt-4 grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-slate-800/70">
                  <p className="text-slate-500">Clean / Raw Rows</p>
                  <p className="mt-0.5 font-mono font-bold">
                    {d.rows ? fmtNum(d.rows) : '—'} / {fmtNum(d.raw_rows ?? d.expected_rows)}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-slate-800/70">
                  <p className="text-slate-500">Phishing Share</p>
                  <p className="mt-0.5 font-mono font-bold">
                    {d.phishing_pct !== undefined ? `${d.phishing_pct}%` : '—'}
                    {d.is_imbalanced && <span className="ml-1 text-amber-500">(Imbal.)</span>}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-slate-800/70">
                  <p className="text-slate-500">Duplicates / Missing</p>
                  <p className="mt-0.5 font-mono font-bold">
                    {d.duplicate_urls !== undefined ? fmtNum(d.duplicate_urls) : '—'} /{' '}
                    {d.missing_url !== undefined ? fmtNum(d.missing_url) : '—'}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-slate-800/70">
                  <p className="text-slate-500">Unique Domains</p>
                  <p className="mt-0.5 font-mono font-bold">{d.unique_domains ? fmtNum(d.unique_domains) : '—'}</p>
                </div>
              </div>
            </div>

            <div className="mt-4 flex flex-wrap gap-2 border-t border-slate-200 pt-3 dark:border-slate-800">
              {d.downloaded && (
                <button onClick={() => openPreview(d.key)} className="btn-secondary px-2.5 py-1.5 text-xs">
                  <Eye className="h-3.5 w-3.5" /> Preview
                </button>
              )}
              {!d.builtin && (
                <>
                  <button
                    onClick={() => {
                      setMappingModal(d)
                      setMapForm({
                        url: d.mapping?.url || d.detected?.url || '',
                        label: d.mapping?.label || d.detected?.label || '',
                        phishing_value: String(d.mapping?.phishing_value ?? d.detected?.phishing_value ?? '1'),
                        timestamp: d.mapping?.timestamp || d.detected?.timestamp || '',
                      })
                    }}
                    className="btn-secondary px-2.5 py-1.5 text-xs"
                  >
                    Map Columns
                  </button>
                  <button
                    onClick={async () => {
                      await api.deleteDataset(d.key)
                      refreshAll()
                    }}
                    className="btn-secondary px-2.5 py-1.5 text-xs text-rose-500"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Cleaning Options + Cross-Dataset Overlap Table */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card p-5">
          <h3 className="text-sm font-semibold">Data Preprocessing &amp; Cleaning Controls</h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Original raw CSVs in <code>datasets/raw/</code> are never modified; cleaned datasets are saved separately in{' '}
            <code>datasets/processed/</code>.
          </p>
          <div className="mt-4 grid grid-cols-2 gap-2.5 text-xs">
            {[
              ['drop_missing', 'Drop missing / empty URLs'],
              ['drop_invalid_urls', 'Drop unparseable URLs'],
              ['drop_duplicates', 'Deduplicate normalized URLs'],
              ['drop_conflicting', 'Drop conflicting-label URLs'],
            ].map(([k, label]) => (
              <label key={k} className="flex items-center gap-2 rounded-lg border border-slate-200 p-2.5 dark:border-slate-800">
                <input
                  type="checkbox"
                  checked={(cleanOpts as any)[k]}
                  onChange={(e) => setCleanOpts({ ...cleanOpts, [k]: e.target.checked })}
                />
                <span>{label}</span>
              </label>
            ))}
          </div>
          <button onClick={handleClean} disabled={running} className="btn-primary mt-4 text-xs">
            <RefreshCw className="h-3.5 w-3.5" /> Re-Run Cleaning &amp; Feature Extraction
          </button>
        </div>

        <div className="card p-5">
          <h3 className="text-sm font-semibold">Cross-Dataset Exact URL Overlaps (Leakage Detection)</h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Every shared URL is automatically stripped from the test set before cross-dataset evaluation.
          </p>
          {quality?.overlaps?.length ? (
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-2">Dataset Pair</th>
                    <th className="py-2">Shared URLs</th>
                    <th className="py-2">Label Agree</th>
                    <th className="py-2">Conflicts</th>
                    <th className="py-2">Share</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {quality.overlaps.map((o: any, i: number) => (
                    <tr key={i}>
                      <td className="py-2 font-medium">
                        {o.a} ∩ {o.b}
                      </td>
                      <td className="py-2 font-mono">{fmtNum(o.shared_urls)}</td>
                      <td className="py-2 font-mono text-emerald-500">{fmtNum(o.label_agree)}</td>
                      <td className="py-2 font-mono text-amber-500">{fmtNum(o.label_conflict)}</td>
                      <td className="py-2 text-slate-500">
                        {o.pct_of_a}% / {o.pct_of_b}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="mt-4 text-xs text-slate-500">Run preprocessing or the pipeline to inspect overlaps.</p>
          )}
        </div>
      </div>

      {/* EDA Section */}
      {eda && (
        <div className="space-y-6">
          <div className="card p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold">Interactive Feature Distribution Explorer (Benign vs Phishing)</h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Compare class-conditional histograms across all 3 datasets (clipped at 99th percentile).
                </p>
              </div>
              <div className="flex flex-wrap gap-2 text-xs">
                <select
                  value={selectedDsHist}
                  onChange={(e) => setSelectedDsHist(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
                >
                  {datasets.filter((d) => d.processed).map((d) => (
                    <option key={d.key} value={d.key}>
                      {d.display}
                    </option>
                  ))}
                </select>
                <select
                  value={selectedHist}
                  onChange={(e) => setSelectedHist(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
                >
                  {(eda.histograms || []).map((h: any) => (
                    <option key={h.feature} value={h.feature}>
                      {h.feature}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div className="mt-4 h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={histData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="bin" tick={{ fontSize: 10 }} interval={2} />
                  <YAxis unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }}
                  />
                  <Legend />
                  <Bar dataKey="Benign" fill="#38bdf8" />
                  <Bar dataKey="Phishing" fill="#f43f5e" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Descriptive Stats & Top Correlations */}
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="card p-5">
              <h3 className="text-sm font-semibold">Summary Statistics &amp; Outlier Rate (IQR)</h3>
              <div className="mt-3 max-h-72 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-white text-slate-500 dark:bg-slate-900">
                    <tr className="border-b border-slate-200 dark:border-slate-800">
                      <th className="py-2">Feature</th>
                      <th className="py-2">Mean</th>
                      <th className="py-2">Std</th>
                      <th className="py-2">Median</th>
                      <th className="py-2">Skew</th>
                      <th className="py-2">Outliers</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 font-mono dark:divide-slate-800">
                    {(eda.describe || []).map((r: any) => (
                      <tr key={r.feature}>
                        <td className="py-1.5 font-sans font-medium">{r.feature}</td>
                        <td className="py-1.5">{r.mean != null ? r.mean.toFixed(2) : '—'}</td>
                        <td className="py-1.5">{r.std != null ? r.std.toFixed(2) : '—'}</td>
                        <td className="py-1.5">{r.median != null ? r.median.toFixed(2) : '—'}</td>
                        <td className="py-1.5">{r.skew != null ? r.skew.toFixed(1) : '—'}</td>
                        <td className="py-1.5">{r.outlier_pct != null ? `${r.outlier_pct.toFixed(1)}%` : '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card p-5">
              <h3 className="text-sm font-semibold">Top Correlated Feature Pairs (Spearman ρ)</h3>
              <div className="mt-3 max-h-72 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-white text-slate-500 dark:bg-slate-900">
                    <tr className="border-b border-slate-200 dark:border-slate-800">
                      <th className="py-2">Feature A</th>
                      <th className="py-2">Feature B</th>
                      <th className="py-2 text-right">Spearman ρ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                    {(eda.top_correlated_pairs || []).map((p: any, i: number) => (
                      <tr key={i}>
                        <td className="py-1.5 font-medium">{p.a}</td>
                        <td className="py-1.5">{p.b}</td>
                        <td className="py-1.5 text-right font-mono font-semibold text-cyan-500">{p.rho.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Publication EDA & Scaling Figures Gallery */}
          <div className="card p-5">
            <h3 className="text-sm font-semibold">EDA, Feature Scaling &amp; Dataset-Shift Figures (Click to Enlarge)</h3>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Generated directly from the cleaned datasets using Matplotlib &amp; Seaborn.
            </p>
            <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {EDA_PLOTS.map((p) => (
                <button
                  key={p.file}
                  onClick={() => setZoomPlot(p.file)}
                  className="group overflow-hidden rounded-xl border border-slate-200 bg-white text-left transition hover:border-indigo-500 dark:border-slate-800 dark:bg-slate-950"
                >
                  <img
                    src={`${plotUrl(p.file)}?v=${version}`}
                    alt={p.title}
                    className="h-44 w-full object-contain bg-white p-1.5 transition group-hover:scale-[1.02]"
                  />
                  <p className="border-t border-slate-200 px-3 py-2 text-xs font-medium dark:border-slate-800">
                    {p.title}
                  </p>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Preview Modal */}
      {preview && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onClick={() => setPreview(null)}>
          <div className="card max-h-[85vh] w-full max-w-4xl overflow-hidden" onClick={(e) => e.stopPropagation()}>
            <div className="card-header flex items-center justify-between">
              <h3 className="text-sm font-bold">Dataset Preview — {preview.key}</h3>
              <button onClick={() => setPreview(null)}>
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="max-h-[70vh] overflow-auto p-4 text-xs">
              <p className="mb-3 text-slate-500">
                Active Mapping: <code>{JSON.stringify(preview.data.mapping)}</code> (Normalized: 1 = Phishing, 0 = Benign)
              </p>
              <table className="w-full text-left">
                <thead className="border-b border-slate-200 dark:border-slate-800">
                  <tr>
                    <th className="py-2 pr-3">Normalized Label</th>
                    <th className="py-2">URL</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {preview.data.mapped_rows.map((r: any, i: number) => (
                    <tr key={i}>
                      <td className="py-2 pr-3">
                        <span className={r.label === 1 ? 'badge-shortcut' : 'badge-stable'}>
                          {r.label === 1 ? '1 (Phishing)' : '0 (Benign)'}
                        </span>
                      </td>
                      <td className="break-all py-2 font-mono text-[11px]">{r.url}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Mapping Modal */}
      {mappingModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onClick={() => setMappingModal(null)}>
          <div className="card w-full max-w-md p-5" onClick={(e) => e.stopPropagation()}>
            <h3 className="text-sm font-bold">Column Mapping — {mappingModal.display}</h3>
            <div className="mt-4 space-y-3 text-xs">
              {['url', 'label', 'phishing_value', 'timestamp'].map((k) => (
                <label key={k} className="block">
                  <span className="font-semibold capitalize">{k.replace('_', ' ')}</span>
                  <input
                    value={(mapForm as any)[k]}
                    onChange={(e) => setMapForm({ ...mapForm, [k]: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-800"
                    placeholder={k === 'timestamp' ? '(optional)' : ''}
                  />
                </label>
              ))}
            </div>
            <div className="mt-4 flex justify-end gap-2">
              <button onClick={() => setMappingModal(null)} className="btn-secondary text-xs">
                Cancel
              </button>
              <button onClick={saveMapping} className="btn-primary text-xs">
                <CheckCircle2 className="h-3.5 w-3.5" /> Save Mapping
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Zoom Image Modal */}
      {zoomPlot && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4" onClick={() => setZoomPlot(null)}>
          <div className="relative max-h-[92vh] max-w-6xl overflow-auto rounded-xl bg-white p-3" onClick={(e) => e.stopPropagation()}>
            <button
              onClick={() => setZoomPlot(null)}
              className="absolute right-3 top-3 rounded-full bg-slate-900 p-1.5 text-white"
            >
              <X className="h-4 w-4" />
            </button>
            <img src={`${plotUrl(zoomPlot)}?v=${version}`} alt={zoomPlot} className="max-h-[85vh] w-auto" />
          </div>
        </div>
      )}
    </div>
  )
}
