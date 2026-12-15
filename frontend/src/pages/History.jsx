import { useEffect, useState } from 'react'
import { api, when } from '../api'
import Result from '../Result.jsx'

export default function History() {
  const [rows, setRows] = useState(null), [open, setOpen] = useState(null)
  useEffect(() => { api('/history').then(setRows).catch(() => setRows([])) }, [])
  const del = async id => {
    if (!confirm('Delete this check?')) return
    await api('/history/' + id, 'DELETE'); setRows(rows.filter(r => r.id !== id))
  }
  return (
    <div>
      <h1 className="font-serif text-3xl font-bold">History</h1>
      <p className="mb-4 text-mut">Your last 50 checks.</p>
      {!rows ? <p>Loading…</p> : rows.length === 0 ? <p className="text-mut">Nothing here yet.</p> : rows.map(c => (
        <div key={c.id} className="border-t border-line py-3.5">
          <div className="flex items-center gap-4">
            <button onClick={() => setOpen(open === c.id ? null : c.id)} className="min-w-0 flex-1 text-left">
              <div className="truncate">{c.text}</div><small className="text-mut">{when(c.created)}</small></button>
            <span className="shrink-0 font-semibold">
              {c.overall_verdict || 'Open to view result'}
            </span>
            <button onClick={() => del(c.id)} className="underline">Delete</button>
          </div>
          {open === c.id && <Result r={c} />}
        </div>))}
    </div>
  )
}
