import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, when } from '../api'
import { useAuth } from '../auth.jsx'

export default function Dashboard() {
  const { user } = useAuth()
  const [s, setS] = useState(null)
  useEffect(() => { api('/stats').then(setS).catch(() => setS({ total: 0, fake: 0, real: 0, recent: [] })) }, [])
  return (
    <div>
      <h1 className="font-serif text-3xl font-bold">Hello, {user.name.split(' ')[0]}</h1>
      <p className="mb-6 text-mut">Here is your activity at a glance.</p>
      {!s ? <p>Loading…</p> : <>
        <div className="mb-6 flex flex-wrap gap-9">
          {[['Checks', s.total], ['High style risk', s.fake], ['Low style risk', s.real]].map(([l, n]) => (
            <div key={l}><div className="font-serif text-4xl font-bold">{n}</div><div className="text-mut">{l}</div></div>))}
        </div>
        <Link to="/verify" className="inline-block rounded-md bg-ink px-5 py-2.5 font-semibold text-white">Verify new text</Link>
        <h2 className="mt-9 mb-2 font-serif text-2xl">Recent checks</h2>
        {s.recent.length === 0 ? <p className="text-mut">Nothing yet. Run your first check from the Verify page.</p> :
          s.recent.map(c => (
            <div key={c.id} className="flex items-center justify-between gap-4 border-t border-line py-3">
              <div className="min-w-0"><div className="truncate">{c.text}</div><small className="text-mut">{when(c.created)}</small></div>
              <span className="shrink-0 font-semibold">
                {c.overall_verdict || 'Open to view result'}
              </span>
            </div>))}
        {s.recent.length > 0 && <Link to="/history" className="mt-3 inline-block underline">See all history</Link>}
      </>}
    </div>
  )
}
