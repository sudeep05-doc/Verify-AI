import { useState } from 'react'
import { api } from '../api'
import { useAuth } from '../auth.jsx'
import Result from '../Result.jsx'
import { field } from './Auth.jsx'

export default function Verify() {
  const { setUser } = useAuth()
  const [text, setText] = useState(''), [res, setRes] = useState(null)
  const [err, setErr] = useState(''), [busy, setBusy] = useState(false)
  const run = async () => {
    setErr('')
    if (text.trim().length < 30) return setErr('Please enter at least 30 characters.')
    setBusy(true); setRes(null)
    try { setRes(await api('/verify', 'POST', { text })) }
    catch (x) { x.status === 401 ? setUser(null) : setErr(x.message) }
    setBusy(false)
  }
  return (
    <div>
      <h1 className="font-serif text-3xl font-bold">Verify text</h1>
      <p className="mb-5 text-mut">Paste a headline, social post or article. English works best.</p>
      <textarea className={`${field} min-h-44 resize-y`} value={text} maxLength={8000} onChange={e => setText(e.target.value)}
        placeholder="Paste text here (at least 30 characters)…" aria-label="Text to verify" />
      <div className="mt-2.5 flex items-center justify-between">
        <span className="text-sm text-mut">{text.length} / 8000</span>
        <button onClick={run} disabled={busy} className="rounded-md bg-ink px-5 py-2.5 font-semibold text-white disabled:opacity-50">{busy ? 'Analyzing…' : 'Verify text'}</button>
      </div>
      <p role="alert" className="mt-2 min-h-6 text-bad">{err}</p>
      {busy && <p className="text-sm text-mut">Reading the text sentence by sentence. The first check after a restart can take longer.</p>}
      {res && <Result r={res} />}
    </div>
  )
}
