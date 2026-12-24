import React, { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api, getStoredToken, setStoredToken } from '../services/api'

interface AuthContextValue {
  authenticated: boolean
  username: string | null
  checking: boolean
  login: (username: string, password: string) => Promise<void>
  logout: () => void
}

const AuthContext = createContext<AuthContextValue>({
  authenticated: false,
  username: null,
  checking: true,
  login: async () => {},
  logout: () => {},
})

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [authenticated, setAuthenticated] = useState(false)
  const [username, setUsername] = useState<string | null>(null)
  const [checking, setChecking] = useState(true)

  useEffect(() => {
    const token = getStoredToken()
    if (!token) {
      setChecking(false)
      return
    }
    api
      .me()
      .then((res) => {
        setAuthenticated(true)
        setUsername(res.username)
      })
      .catch(() => {
        setStoredToken(null)
        setAuthenticated(false)
        setUsername(null)
      })
      .finally(() => setChecking(false))
  }, [])

  const login = useCallback(async (u: string, p: string) => {
    const res = await api.login(u, p)
    setStoredToken(res.access_token)
    setAuthenticated(true)
    setUsername(res.username)
  }, [])

  const logout = useCallback(() => {
    setStoredToken(null)
    setAuthenticated(false)
    setUsername(null)
  }, [])

  return (
    <AuthContext.Provider value={{ authenticated, username, checking, login, logout }}>
      {children}
    </AuthContext.Provider>
  )
}

export const useAuth = () => useContext(AuthContext)
