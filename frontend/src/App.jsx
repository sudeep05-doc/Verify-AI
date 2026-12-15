import { Link, NavLink, Navigate, Outlet, Route, Routes } from 'react-router-dom'
import { useAuth } from './auth.jsx'
import Landing from './pages/Landing.jsx'
import Auth from './pages/Auth.jsx'
import Dashboard from './pages/Dashboard.jsx'
import Verify from './pages/Verify.jsx'
import History from './pages/History.jsx'
import Profile from './pages/Profile.jsx'

function Layout() {
  const { user, logout } = useAuth()
  if (user === undefined) return <p className="p-8">Loading…</p>
  if (!user) return <Navigate to="/login" replace />
  const nav = ({ isActive }) => `rounded-md px-3 py-2 ${isActive ? 'bg-white/15 text-white' : 'text-slate-300 hover:text-white'}`
  return (
    <div className="grid min-h-screen md:grid-cols-[230px_1fr]">
      <aside className="flex flex-wrap items-center gap-1 bg-ink p-4 text-white md:flex-col md:items-stretch md:p-5">
        <Link to="/" className="mr-4 font-serif text-2xl font-bold md:mb-6">FactChecker.ai</Link>
        <NavLink to="/dashboard" className={nav}>Dashboard</NavLink>
        <NavLink to="/verify" className={nav}>Verify</NavLink>
        <NavLink to="/history" className={nav}>History</NavLink>
        <NavLink to="/profile" className={nav}>Profile</NavLink>
        <div className="ml-auto break-all text-sm text-slate-300 md:mt-auto md:ml-0">
          <b className="block text-white">{user.name}</b>{user.email}
          <button onClick={logout} className="mt-1 block underline">Log out</button>
        </div>
      </aside>
      <main className="w-full max-w-4xl px-5 py-8 md:px-10"><Outlet /></main>
    </div>
  )
}

const NotFound = () => (
  <div className="mx-auto max-w-md p-10 text-center">
    <h1 className="font-serif text-4xl">Page not found</h1>
    <Link to="/" className="mt-4 inline-block underline">Back to home</Link>
  </div>
)

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="/login" element={<Auth mode="login" />} />
      <Route path="/signup" element={<Auth mode="signup" />} />
      <Route element={<Layout />}>
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/verify" element={<Verify />} />
        <Route path="/history" element={<History />} />
        <Route path="/profile" element={<Profile />} />
      </Route>
      <Route path="*" element={<NotFound />} />
    </Routes>
  )
}
