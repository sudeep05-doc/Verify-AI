import { useState } from 'react'
import { Link, Navigate, useNavigate } from 'react-router-dom'
import { useAuth } from '../auth.jsx'

export const field = 'w-full rounded-md border border-slate-400 bg-white px-3 py-2.5'
export default function Auth({ mode }) {
  const su = mode === 'signup'
  const { user, login, signup } = useAuth()
  const nav = useNavigate()
  const [f, setF] = useState({ name: '', email: '', password: '' })
  const [err, setErr] = useState(''), [busy, setBusy] = useState(false)
  if (user) return <Navigate to="/dashboard" replace />
  const set = k => e => setF({ ...f, [k]: e.target.value })
  const submit = async e => {
    e.preventDefault(); setBusy(true); setErr('')
    try { await (su ? signup(f) : login({ email: f.email, password: f.password })); nav('/dashboard') }
    catch (x) { setErr(x.message); setBusy(false) }
  }
  return (
    <div className="mx-auto max-w-sm px-6 py-10">
      <Link to="/" className="font-serif text-2xl font-bold">FactChecker.ai</Link>
      <h1 className="mt-8 mb-4 font-serif text-4xl font-bold">{su ? 'Create your account' : 'Welcome back'}</h1>
      <form onSubmit={submit} className="space-y-3.5">
        {su && <label className="block font-medium">Name<input className={field} value={f.name} onChange={set('name')} autoComplete="name" required /></label>}
        <label className="block font-medium">Email<input className={field} type="email" value={f.email} onChange={set('email')} autoComplete="email" required /></label>
        <label className="block font-medium">Password{su && ' (at least 8 characters)'}
          <input className={field} type="password" value={f.password} onChange={set('password')} autoComplete={su ? 'new-password' : 'current-password'} required /></label>
        <p role="alert" className="min-h-6 text-bad">{err}</p>
        <button disabled={busy} className="w-full rounded-md bg-ink py-2.5 font-semibold text-white disabled:opacity-50">{su ? 'Create account' : 'Log in'}</button>
      </form>
      <p className="mt-4">{su ? <>Already registered? <Link className="underline" to="/login">Log in</Link></> : <>New here? <Link className="underline" to="/signup">Create an account</Link></>}</p>
    </div>
  )
}
