import React from 'react'
import { BrowserRouter, Navigate, Outlet, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { PublicLayout } from './components/PublicLayout'
import { Spinner } from './components/Ui'
import { AuthProvider, useAuth } from './hooks/useAuth'
import { JobProvider } from './hooks/useJob'
import { AdminLoginPage } from './pages/AdminLoginPage'
import { DashboardPage } from './pages/DashboardPage'
import { DatasetsPage } from './pages/DatasetsPage'
import { EvaluationPage } from './pages/EvaluationPage'
import { FssPage } from './pages/FssPage'
import { PredictShapPage } from './pages/PredictShapPage'
import { PublicInsightsPage } from './pages/PublicInsightsPage'
import { PublicScannerPage } from './pages/PublicScannerPage'
import { ReportsAboutPage } from './pages/ReportsAboutPage'
import { RobustnessPage } from './pages/RobustnessPage'

function PublicShell() {
  return (
    <PublicLayout>
      <Outlet />
    </PublicLayout>
  )
}

function AdminGuard() {
  const { authenticated, checking } = useAuth()
  if (checking) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-950">
        <Spinner label="Verifying researcher session..." />
      </div>
    )
  }
  if (!authenticated) return <Navigate to="/admin/login" replace />
  return (
    <Layout>
      <Outlet />
    </Layout>
  )
}

export function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <JobProvider>
          <Routes>
            {/* Public End-User Portal (Default) */}
            <Route element={<PublicShell />}>
              <Route path="/" element={<PublicScannerPage />} />
              <Route path="/insights" element={<PublicInsightsPage />} />
            </Route>

            {/* Researcher / Admin Login */}
            <Route path="/admin/login" element={<AdminLoginPage />} />

            {/* Login-Protected Researcher / Admin Studio */}
            <Route path="/admin" element={<AdminGuard />}>
              <Route index element={<DashboardPage />} />
              <Route path="datasets" element={<DatasetsPage />} />
              <Route path="fss" element={<FssPage />} />
              <Route path="evaluation" element={<EvaluationPage />} />
              <Route path="robustness" element={<RobustnessPage />} />
              <Route path="shap" element={<PredictShapPage />} />
              <Route path="reports" element={<ReportsAboutPage />} />
            </Route>

            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </JobProvider>
      </AuthProvider>
    </BrowserRouter>
  )
}

export default App
