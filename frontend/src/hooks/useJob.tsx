import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { api } from '../services/api'
import { JobStatus } from '../types/dbpd'

interface JobContextValue {
  job: JobStatus | null
  running: boolean
  version: number
  watchJob: (jobId: string) => void
  refreshAll: () => void
}

const JobContext = createContext<JobContextValue>({
  job: null,
  running: false,
  version: 0,
  watchJob: () => {},
  refreshAll: () => {},
})

export function JobProvider({ children }: { children: React.ReactNode }) {
  const [job, setJob] = useState<JobStatus | null>(null)
  const [version, setVersion] = useState(0)
  const jobIdRef = useRef<string | null>(null)
  const timerRef = useRef<number | null>(null)

  const refreshAll = useCallback(() => setVersion((v) => v + 1), [])

  const stopTimer = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
  }

  const poll = useCallback(async () => {
    const id = jobIdRef.current
    try {
      const st: JobStatus = id ? await api.jobStatus(id) : await api.latestStatus()
      setJob(st)
      if (st.status === 'completed' || st.status === 'failed') {
        stopTimer()
        if (st.status === 'completed') {
          setVersion((v) => v + 1)
        }
      }
    } catch {
      // backend might be restarting
    }
  }, [])

  const watchJob = useCallback(
    (jobId: string) => {
      jobIdRef.current = jobId
      setJob({ job_id: jobId, status: 'queued', percent: 0, message: 'Starting job...', logs: [] })
      stopTimer()
      poll()
      timerRef.current = window.setInterval(poll, 1200)
    },
    [poll]
  )

  useEffect(() => {
    api
      .latestStatus()
      .then((st: JobStatus) => {
        if (st && st.job_id) {
          setJob(st)
          if (st.status === 'queued' || st.status === 'running') {
            watchJob(st.job_id)
          }
        }
      })
      .catch(() => {})
    return stopTimer
  }, [watchJob])

  const running = job?.status === 'queued' || job?.status === 'running'
  return (
    <JobContext.Provider value={{ job, running, version, watchJob, refreshAll }}>
      {children}
    </JobContext.Provider>
  )
}

export const useJob = () => useContext(JobContext)
