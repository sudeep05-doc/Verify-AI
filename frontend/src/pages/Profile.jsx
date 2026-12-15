import { useState } from 'react'
import { api } from '../api'
import { useAuth } from '../auth.jsx'
import { field } from './Auth.jsx'

const Msg = ({ m }) => m && <p role="status" className={m.ok ? 'text-ok' : 'text-bad'}>{m.t}</p>
const btn = 'rounded-md bg-ink px-4 py-2 font-semibold text-white'

export default function Profile() {
  const { user, setUser } = useAuth()
  const [name, setName] = useState(user.name), [pw, setPw] = useState({ current: '', new: '' }), [del, setDel] = useState('')
  const [m1, setM1] = useState(null), [m2, setM2] = useState(null), [m3, setM3] = useState(null)
  const act = (set, fn) => async e => { e.preventDefault(); try { set({ ok: true, t: await fn() }) } catch (x) { set({ ok: false, t: x.message }) } }
  return (
    <div className="max-w-md">
      <h1 className="mb-6 font-serif text-3xl font-bold">Profile</h1>
      <form onSubmit={act(setM1, async () => { setUser(await api('/me', 'PATCH', { name })); return 'Name updated.' })} className="mb-9 space-y-2">
        <h2 className="font-serif text-xl">Display name</h2>
        <input className={field} value={name} onChange={e => setName(e.target.value)} required aria-label="Name" />
        <button className={btn}>Save name</button><Msg m={m1} />
      </form>
      <form onSubmit={act(setM2, async () => { await api('/me/password', 'POST', pw); setPw({ current: '', new: '' }); return 'Password changed.' })} className="mb-9 space-y-2">
        <h2 className="font-serif text-xl">Change password</h2>
        <input className={field} type="password" placeholder="Current password" value={pw.current} onChange={e => setPw({ ...pw, current: e.target.value })} autoComplete="current-password" required />
        <input className={field} type="password" placeholder="New password (8+ characters)" value={pw.new} onChange={e => setPw({ ...pw, new: e.target.value })} autoComplete="new-password" required />
        <button className={btn}>Update password</button><Msg m={m2} />
      </form>
      <form onSubmit={act(setM3, async () => {
        if (!confirm('Permanently delete your account and all history?')) return 'Cancelled.'
        await api('/me/delete', 'POST', { password: del }); setUser(null); return 'Deleted.' })} className="space-y-2 border-t border-line pt-6">
        <h2 className="font-serif text-xl text-bad">Delete account</h2>
        <p className="text-mut">This removes your account and every saved check. It cannot be undone.</p>
        <input className={field} type="password" placeholder="Confirm with your password" value={del} onChange={e => setDel(e.target.value)} required />
        <button className="rounded-md bg-bad px-4 py-2 font-semibold text-white">Delete my account</button><Msg m={m3} />
      </form>
    </div>
  )
}
