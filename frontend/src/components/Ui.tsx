import React from 'react'
import { AlertCircle, CheckCircle2, Info, Loader2, Play } from 'lucide-react'

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${(v * 100).toFixed(digits)}%`
}

export function fmtNum(v: number | null | undefined, digits = 0): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return v.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })
}

export function KpiCard({
  label,
  value,
  sub,
  icon,
  accent = 'indigo',
}: {
  label: string
  value: string | number
  sub?: string
  icon?: React.ReactNode
  accent?: 'indigo' | 'emerald' | 'rose' | 'cyan' | 'amber'
}) {
  const ring = {
    indigo: 'bg-indigo-500/15 text-indigo-500 dark:text-indigo-400',
    emerald: 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400',
    rose: 'bg-rose-500/15 text-rose-600 dark:text-rose-400',
    cyan: 'bg-cyan-500/15 text-cyan-600 dark:text-cyan-400',
    amber: 'bg-amber-500/15 text-amber-600 dark:text-amber-400',
  }[accent]

  return (
    <div className="card p-6 transition hover:border-indigo-500/40">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{label}</p>
          <p className="mt-2 text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">{value}</p>
          {sub && <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400">{sub}</p>}
        </div>
        {icon && <div className={`rounded-xl p-3 ${ring}`}>{icon}</div>}
      </div>
    </div>
  )
}

export function EmptyState({
  title,
  description,
  actionLabel,
  onAction,
}: {
  title: string
  description: string
  actionLabel?: string
  onAction?: () => void
}) {
  return (
    <div className="card flex flex-col items-center justify-center px-6 py-14 text-center">
      <div className="rounded-full bg-indigo-500/15 p-3 text-indigo-500 dark:text-indigo-400">
        <Info className="h-6 w-6" />
      </div>
      <h3 className="mt-4 text-base font-semibold text-slate-900 dark:text-white">{title}</h3>
      <p className="mt-1.5 max-w-md text-sm text-slate-500 dark:text-slate-400">{description}</p>
      {actionLabel && onAction && (
        <button onClick={onAction} className="btn-primary mt-5">
          <Play className="h-4 w-4" /> {actionLabel}
        </button>
      )}
    </div>
  )
}

export function Banner({
  tone = 'info',
  title,
  children,
}: {
  tone?: 'info' | 'warning' | 'danger' | 'success'
  title?: string
  children: React.ReactNode
}) {
  const styles = {
    info: 'border-cyan-500/30 bg-cyan-500/10 text-cyan-900 dark:text-cyan-200',
    warning: 'border-amber-500/30 bg-amber-500/10 text-amber-900 dark:text-amber-200',
    danger: 'border-rose-500/30 bg-rose-500/10 text-rose-900 dark:text-rose-200',
    success: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-900 dark:text-emerald-200',
  }[tone]
  const Icon = tone === 'success' ? CheckCircle2 : tone === 'info' ? Info : AlertCircle

  return (
    <div className={`flex items-start gap-3 rounded-xl border px-4 py-3 text-sm ${styles}`}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="min-w-0 flex-1">
        {title && <p className="font-semibold">{title}</p>}
        <div className={title ? 'mt-0.5 opacity-90' : ''}>{children}</div>
      </div>
    </div>
  )
}

export function Spinner({ label = 'Loading...' }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2.5 py-12 text-sm text-slate-500 dark:text-slate-400">
      <Loader2 className="h-5 w-5 animate-spin text-indigo-500" />
      <span>{label}</span>
    </div>
  )
}
