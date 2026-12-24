import React, { useEffect, useState } from 'react'
import { Link, NavLink, useNavigate } from 'react-router-dom'
import {
  Activity,
  BarChart3,
  Database,
  ExternalLink,
  FileText,
  GitCompare,
  Loader2,
  LogOut,
  Menu,
  Moon,
  SearchCode,
  ShieldAlert,
  ShieldCheck,
  Sun,
  X,
} from 'lucide-react'
import { useAuth } from '../hooks/useAuth'
import { useJob } from '../hooks/useJob'

const NAV = [
  { to: '/admin', label: 'Research Dashboard', icon: Activity, end: true },
  { to: '/admin/datasets', label: 'Datasets & EDA', icon: Database },
  { to: '/admin/fss', label: 'Feature Stability (FSS)', icon: BarChart3 },
  { to: '/admin/evaluation', label: 'Cross-Dataset & Models', icon: GitCompare },
  { to: '/admin/robustness', label: 'Shortcut-Flip Attack', icon: ShieldAlert },
  { to: '/admin/shap', label: 'Predict & SHAP Lab', icon: SearchCode },
  { to: '/admin/reports', label: 'Reports & Experiments', icon: FileText },
]

export function Layout({ children }: { children: React.ReactNode }) {
  const [dark, setDark] = useState(true)
  const [open, setOpen] = useState(false)
  const { job, running } = useJob()
  const { username, logout } = useAuth()
  const navigate = useNavigate()

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
  }, [dark])

  const handleLogout = () => {
    logout()
    navigate('/', { replace: true })
  }

  const sidebarContent = (
    <div className="flex h-full flex-col bg-slate-900 text-slate-100">
      <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 shadow-md shadow-indigo-500/20">
            <ShieldCheck className="h-5 w-5 text-white" />
          </div>
          <div>
            <p className="text-base font-bold tracking-tight text-white">VerifyURL</p>
            <p className="text-xs text-cyan-400">Researcher Studio</p>
          </div>
        </div>
        <button onClick={() => setOpen(false)} className="rounded p-1 text-slate-400 hover:text-white lg:hidden">
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={() => setOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-lg px-3.5 py-2.5 text-sm font-medium transition ${
                isActive
                  ? 'bg-indigo-600 text-white shadow-sm shadow-indigo-600/30'
                  : 'text-slate-300 hover:bg-slate-800 hover:text-white'
              }`
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="truncate">{label}</span>
          </NavLink>
        ))}
      </nav>

      {running && job && (
        <div className="mx-3 mb-3 rounded-lg border border-indigo-500/40 bg-indigo-500/10 p-3 text-xs">
          <div className="flex items-center justify-between font-medium text-indigo-300">
            <span className="flex items-center gap-1.5">
              <Loader2 className="h-3.5 w-3.5 animate-spin" /> Running
            </span>
            <span>{job.percent?.toFixed(0)}%</span>
          </div>
          <p className="mt-1 truncate text-slate-300">{job.step_label || job.message}</p>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div className="h-full bg-cyan-400 transition-all duration-300" style={{ width: `${job.percent || 0}%` }} />
          </div>
        </div>
      )}

      <div className="space-y-2 border-t border-slate-800 px-4 py-4 text-xs text-slate-400">
        <Link
          to="/"
          className="flex items-center justify-center gap-2 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 font-medium text-slate-200 transition hover:border-cyan-400/50 hover:text-white"
        >
          <ExternalLink className="h-3.5 w-3.5" /> Public User Portal
        </Link>
        <div className="pt-1">
          <p className="font-semibold text-slate-200">M. Zohaib (FA23-BSE-048)</p>
          <p className="font-semibold text-slate-200">Abdul Rehman (FA23-BSE-021)</p>
        </div>
      </div>
    </div>
  )

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <aside className="hidden w-72 shrink-0 border-r border-slate-800 lg:sticky lg:top-0 lg:block lg:h-screen">
        {sidebarContent}
      </aside>

      {open && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-72">{sidebarContent}</div>
          <div className="flex-1 bg-black/60" onClick={() => setOpen(false)} />
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-200 bg-white/85 px-5 py-3.5 backdrop-blur dark:border-slate-800 dark:bg-slate-900/85 lg:px-8">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setOpen(true)}
              className="rounded-lg border border-slate-300 p-2 text-slate-600 dark:border-slate-700 dark:text-slate-300 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h1 className="text-base font-bold text-slate-900 dark:text-white sm:text-lg">
                VerifyURL — Researcher Studio
              </h1>
              <p className="hidden text-xs text-slate-500 dark:text-slate-400 sm:block">
                Feature-Stability-Aware Cross-Dataset Evaluation of URL-Based Phishing Classifiers
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <a
              href="http://127.0.0.1:8000/docs"
              target="_blank"
              rel="noreferrer"
              className="hidden rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800 sm:inline-block"
            >
              API Docs
            </a>
            <button
              onClick={() => setDark((d) => !d)}
              className="rounded-lg border border-slate-300 p-2 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              title="Toggle theme"
            >
              {dark ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-indigo-600" />}
            </button>
            <button
              onClick={handleLogout}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs font-semibold text-rose-600 transition hover:bg-rose-500/20 dark:text-rose-400"
              title={`Signed in as ${username}`}
            >
              <LogOut className="h-3.5 w-3.5" /> Logout
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1400px] flex-1 px-5 py-7 lg:px-8">{children}</main>
      </div>
    </div>
  )
}
