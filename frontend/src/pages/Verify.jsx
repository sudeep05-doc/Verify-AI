import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useAuth } from '../auth.jsx'
import Result from '../Result.jsx'
import { Icon, Pill } from '../ui.jsx'

const MAX = 8000
const MIN = 30
const EXAMPLES = [
  { label: 'Science', text: 'DNA, or deoxyribonucleic acid, is a molecule that carries the genetic instructions of all known living organisms. It is composed of two polynucleotide chains that coil around each other to form a double helix. The double helix structure of DNA was discovered by James Watson and Francis Crick in 1953.' },
  { label: 'Landmark', text: 'The Eiffel Tower (completed in 1889) is located in Paris, is 330 metres tall, and was designed by the company of Gustave Eiffel.' },
  { label: 'Myth', text: 'The Great Wall of China is the only man-made structure visible from the Moon with the naked eye.' },
  { label: 'Space', text: 'Mars has two moons, Phobos and Deimos. Jupiter is the largest planet in the Solar System.' },
]
const STAGES = [
  { icon: 'split', label: 'Splitting text into claims' },
  { icon: 'search', label: 'Searching Wikipedia & news' },
  { icon: 'scale', label: 'Scoring evidence with NLI' },
  { icon: 'shield', label: 'Building the verdict' },
]

export default function Verify() {
  const { setUser } = useAuth()
  const [text, setText] = useState(''), [res, setRes] = useState(null)
  const [err, setErr] = useState(''), [busy, setBusy] = useState(false), [stage, setStage] = useState(0)
  const resultRef = useRef(null)

  useEffect(() => {
    if (!busy) return
    setStage(0)
    const t = setInterval(() => setStage(s => Math.min(s + 1, STAGES.length - 1)), 2200)
    return () => clearInterval(t)
  }, [busy])
  useEffect(() => { if (res) resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }, [res])

  const run = async () => {
    setErr('')
    if (text.trim().length < MIN) return setErr(`Please enter at least ${MIN} characters.`)
    setBusy(true); setRes(null)
    try { setRes(await api('/verify', 'POST', { text })) }
    catch (x) { x.status === 401 ? setUser(null) : setErr(x.message) }
    setBusy(false)
  }
  const onKey = e => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); run() } }
  const used = text.length / MAX
  const words = text.trim() ? text.trim().split(/\s+/).length : 0

  return (
    <div>
      <Pill><Icon name="sparkles" className="h-3.5 w-3.5" /> Claim verification</Pill>
      <h1 className="mt-3 font-display text-3xl font-extrabold sm:text-4xl">Verify <span className="text-gradient">text</span></h1>
      <p className="mt-1 text-mut">Paste a headline, social post or article. English works best.</p>

      <div className="glass mt-6 rounded-3xl p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <span className="text-sm text-mut">Try an example:</span>
          {EXAMPLES.map(ex => (
            <button key={ex.label} onClick={() => { setText(ex.text); setErr('') }} disabled={busy}
              className="rounded-full bg-white/80 px-3 py-1.5 text-xs font-semibold text-slate-700 ring-1 ring-line transition hover:-translate-y-0.5 hover:text-brand hover:ring-indigo-200 disabled:opacity-50">
              {ex.label}
            </button>
          ))}
        </div>
        <div className="relative">
          <textarea className="field min-h-52 resize-y !rounded-2xl text-[15px] leading-7" value={text} maxLength={MAX}
            onChange={e => setText(e.target.value)} onKeyDown={onKey} disabled={busy}
            placeholder="Paste text here (at least 30 characters)…" aria-label="Text to verify" />
          {text && !busy && (
            <button onClick={() => { setText(''); setRes(null); setErr('') }} aria-label="Clear text"
              className="absolute top-3 right-3 grid h-8 w-8 place-items-center rounded-lg bg-white/90 text-slate-400 shadow-sm hover:text-ink">
              <Icon name="close" className="h-4 w-4" />
            </button>
          )}
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-4">
          <div className="min-w-40 flex-1">
            <div className="flex justify-between text-xs text-mut">
              <span>{words} {words === 1 ? 'word' : 'words'}</span>
              <span className="tabular-nums">{text.length.toLocaleString()} / {MAX.toLocaleString()}</span>
            </div>
            <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-slate-100">
              <div className={`h-full rounded-full transition-all ${used > 0.9 ? 'bg-rose-400' : text.trim().length >= MIN ? 'bg-gradient-brand' : 'bg-amber-300'}`}
                style={{ width: `${Math.max(used * 100, text ? 1 : 0)}%` }} />
            </div>
          </div>
          <span className="hidden items-center gap-1 text-xs text-mut sm:flex">
            <kbd className="rounded-md bg-white px-1.5 py-0.5 font-sans ring-1 ring-line">⌘/Ctrl</kbd>+<kbd className="rounded-md bg-white px-1.5 py-0.5 font-sans ring-1 ring-line">Enter</kbd>
          </span>
          <button onClick={run} disabled={busy} className="btn-primary">
            {busy ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" /> Analyzing…</> : <><Icon name="shield" className="h-4 w-4" /> Verify text</>}
          </button>
        </div>
        {err && <p role="alert" className="mt-3 flex items-center gap-2 rounded-xl bg-rose-50 px-3 py-2.5 text-sm text-rose-700 ring-1 ring-rose-200">
          <Icon name="alert" className="h-4 w-4 shrink-0" />{err}</p>}
      </div>

      {busy && (
        <div className="glass mt-6 animate-fade-up rounded-3xl p-6" aria-live="polite">
          <ol className="grid gap-3 sm:grid-cols-4">
            {STAGES.map((s, i) => (
              <li key={s.label} className={`flex items-center gap-3 rounded-2xl p-3 transition ${i === stage ? 'bg-white shadow-md' : ''} ${i > stage ? 'opacity-45' : ''}`}>
                <span className={`grid h-9 w-9 shrink-0 place-items-center rounded-xl text-white transition ${i < stage ? 'bg-emerald-500' : i === stage ? 'bg-gradient-brand animate-pulse' : 'bg-slate-300'}`}>
                  <Icon name={i < stage ? 'check' : s.icon} className="h-4 w-4" />
                </span>
                <span className="text-sm font-medium">{s.label}</span>
              </li>
            ))}
          </ol>
          <div className="mt-5 space-y-3">{[0, 1, 2].map(i => <div key={i} className="h-14 rounded-2xl skeleton" />)}</div>
          <p className="mt-4 text-center text-xs text-mut">The first check after a restart can take longer while the models load.</p>
        </div>
      )}

      <div ref={resultRef} className="scroll-mt-28">{res && <Result r={res} />}</div>
    </div>
  )
}
