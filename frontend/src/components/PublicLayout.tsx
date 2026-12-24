import React, { useEffect, useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { BarChart3, Lock, Moon, Search, ShieldCheck, Sun } from 'lucide-react'
import { useAuth } from '../hooks/useAuth'

export function PublicLayout({ children }: { children: React.ReactNode }) {
  const [dark, setDark] = useState(true)
  const { authenticated } = useAuth()

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
  }, [dark])

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <header className="sticky top-0 z-30 border-b border-slate-200/90 bg-white/90 backdrop-blur dark:border-slate-800 dark:bg-slate-900/90">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-5 py-3.5">
          <Link to="/" className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 shadow-md shadow-indigo-500/25">
              <ShieldCheck className="h-5 w-5 text-white" />
            </div>
            <div>
              <span className="text-lg font-extrabold tracking-tight text-slate-900 dark:text-white">VerifyURL</span>
              <p className="hidden text-xs text-slate-500 dark:text-slate-400 sm:block">
                De-Biased AI Phishing URL Checker
              </p>
            </div>
          </Link>

          <nav className="flex items-center gap-1.5 sm:gap-2">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                `inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition ${
                  isActive
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800'
                }`
              }
            >
              <Search className="h-4 w-4" /> URL Scanner
            </NavLink>
            <NavLink
              to="/insights"
              className={({ isActive }) =>
                `inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition ${
                  isActive
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800'
                }`
              }
            >
              <BarChart3 className="h-4 w-4" /> How It Works
            </NavLink>
          </nav>

          <div className="flex items-center gap-2.5">
            <button
              onClick={() => setDark((d) => !d)}
              className="rounded-lg border border-slate-300 p-2.5 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              title="Toggle light / dark theme"
            >
              {dark ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-indigo-600" />}
            </button>
            <Link
              to={authenticated ? '/admin' : '/admin/login'}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 transition hover:border-indigo-500 hover:text-indigo-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <Lock className="h-4 w-4" />
              <span className="hidden sm:inline">{authenticated ? 'Researcher Studio' : 'Researcher Login'}</span>
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-5 py-8">{children}</main>

      <footer className="border-t border-slate-200 bg-white/60 py-6 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900/40 dark:text-slate-400">
        <div className="mx-auto max-w-6xl px-5">
          <p className="font-semibold text-slate-700 dark:text-slate-200">
            VerifyURL — Feature-Stability-Aware Cross-Dataset Phishing URL Detection
          </p>
          <p className="mt-1 text-xs">
            Built by <strong>M. Zohaib (FA23-BSE-048)</strong> &amp; <strong>Abdul Rehman (FA23-BSE-021)</strong> ·
            100% Offline Lexical Analysis (Submitted URLs are never visited)
          </p>
        </div>
      </footer>
    </div>
  )
}
