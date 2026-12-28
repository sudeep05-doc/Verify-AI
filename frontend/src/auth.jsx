import { createContext, useContext, useEffect, useState } from 'react'
import { api } from './api'

const Ctx = createContext(null)
export const useAuth = () => useContext(Ctx)
export const CHAT_STORE = 'verify-ai-chat'
// The next person to use this tab must not see the last one's chat.
const forgetChat = () => { try { sessionStorage.removeItem(CHAT_STORE) } catch { /* blocked */ } }

export function AuthProvider({ children }) {
  const [user, setUser] = useState(undefined) // undefined = still checking
  useEffect(() => { api('/me').then(setUser).catch(() => setUser(null)) }, [])
  const value = {
    user, setUser,
    login: async b => setUser(await api('/login', 'POST', b)),
    signup: async b => setUser(await api('/signup', 'POST', b)),
    logout: async () => { await api('/logout', 'POST'); forgetChat(); setUser(null) },
    forgetChat,
  }
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}
