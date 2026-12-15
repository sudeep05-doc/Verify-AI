import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Link } from 'react-router-dom'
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
const READ_STAGE = { icon: 'news', label: 'Reading the article' }
const STAGES = [
  { icon: 'split', label: 'Splitting text into claims' },
  { icon: 'search', label: 'Searching Wikipedia & news' },
  { icon: 'scale', label: 'Scoring evidence with NLI' },
  { icon: 'shield', label: 'Building the verdict' },
]

function GuestBanner({ guest }) {
  const left = guest.remaining
  return (
    <div className="mt-5 flex flex-wrap items-center gap-3 rounded-2xl bg-indigo-50/80 px-4 py-3 text-sm ring-1 ring-indigo-100">
      <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-gradient-brand text-white"><Icon name="sparkles" className="h-4 w-4" /></span>
      <span className="min-w-0 flex-1 text-slate-700">
        <b className="text-ink">Guest mode:</b>{' '}
        {left > 0
          ? <>{left} of {guest.limit} free checks left. Create a free account for unlimited checks and a saved history.</>
          : <>You've used your {guest.limit} free checks. Create a free account or log in to keep verifying.</>}
      </span>
      <span className="flex gap-2">
        <Link to="/login?next=/verify" className="rounded-lg px-3 py-1.5 font-semibold text-slate-700 hover:bg-white">Log in</Link>
        <Link to="/signup?next=/verify" className="btn-primary !px-3 !py-1.5 text-sm">Sign up free</Link>
      </span>
    </div>
  )
}

function SignUpPrompt({ limit, onClose }) {
  const firstButton = useRef(null)
  useEffect(() => {
    firstButton.current?.focus()
    const onKey = e => { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose])
  // Rendered into <body>: the page's fade-in animation would otherwise trap the overlay.
  return createPortal(
    <div className="fixed inset-0 z-[60] grid place-items-center overflow-y-auto bg-slate-900/40 p-4 backdrop-blur-sm" onMouseDown={e => { if (e.target === e.currentTarget) onClose() }}>
      <div role="dialog" aria-modal="true" aria-labelledby="signup-prompt-title"
        className="relative w-full max-w-md animate-fade-up overflow-hidden rounded-3xl bg-white p-7 text-center shadow-2xl">
        <button onClick={onClose} aria-label="Close" className="absolute top-3 right-3 grid h-9 w-9 place-items-center rounded-xl text-slate-400 hover:bg-slate-100 hover:text-ink">
          <Icon name="close" className="h-4 w-4" />
        </button>
        <span className="mx-auto grid h-14 w-14 place-items-center rounded-2xl bg-gradient-brand text-white shadow-lg"><Icon name="shield" className="h-7 w-7" /></span>
        <h2 id="signup-prompt-title" className="mt-4 font-display text-2xl font-extrabold">You've used your {limit} free checks</h2>
        <p className="mt-2 text-mut">Create a free account or log in to keep verifying facts. It takes less than a minute.</p>
        <ul className="mx-auto mt-5 max-w-xs space-y-2 text-left text-sm">
          {['Unlimited fact checks', 'Check news links and text', 'Your checks saved in History'].map(t => (
            <li key={t} className="flex items-center gap-2"><Icon name="check" className="h-4 w-4 shrink-0 text-emerald-500" />{t}</li>
          ))}
        </ul>
        <div className="mt-6 grid gap-2">
          <Link ref={firstButton} to="/signup?next=/verify" className="btn-primary justify-center">Create free account</Link>
          <Link to="/login?next=/verify" className="btn-ghost justify-center">I already have an account</Link>
        </div>
        <button onClick={onClose} className="mt-3 text-sm font-medium text-mut hover:text-ink">Maybe later</button>
      </div>
    </div>,
    document.body,
  )
}

export default function Verify() {
  const { user, setUser } = useAuth()
  const [guest, setGuest] = useState(null), [prompt, setPrompt] = useState(false)
  const [mode, setMode] = useState('text'), [url, setUrl] = useState('')
  const [text, setText] = useState(''), [res, setRes] = useState(null)
  const [err, setErr] = useState(''), [busy, setBusy] = useState(false), [stage, setStage] = useState(0)
  const resultRef = useRef(null)
  const stages = mode === 'url' ? [READ_STAGE, ...STAGES.slice(1)] : STAGES

  useEffect(() => {
    if (!busy) return
    setStage(0)
    const t = setInterval(() => setStage(s => Math.min(s + 1, STAGES.length - 1)), mode === 'url' ? 3000 : 2200)
    return () => clearInterval(t)
  }, [busy, mode])
  useEffect(() => {
    if (user) { setGuest(null); return }
    api('/guest').then(setGuest).catch(() => {})
  }, [user])
  useEffect(() => { if (res) resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }, [res])

  const run = async () => {
    setErr('')
    if (!user && guest && guest.remaining <= 0) return setPrompt(true)
    if (mode === 'url' && !/^(https?:\/\/)?[^\s/]+\.[^\s]{2,}/i.test(url.trim())) return setErr('Please paste a full news link, for example https://www.example.com/news/story.')
    if (mode === 'text' && text.trim().length < MIN) return setErr(`Please enter at least ${MIN} characters.`)
    setBusy(true); setRes(null)
    try {
      const out = await api('/verify', 'POST', mode === 'url' ? { url: url.trim() } : { text })
      setRes(out)
      if (out.guest) setGuest(out.guest)
    } catch (x) {
      if (x.status === 403 && !user) { setGuest(g => g && { ...g, remaining: 0, used: g.limit }); setPrompt(true) }
      else if (x.status === 401) setUser(null)
      else setErr(x.message)
    }
    setBusy(false)
  }
  const onKey = e => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); run() } }
  const used = text.length / MAX
  const words = text.trim() ? text.trim().split(/\s+/).length : 0

  return (
    <div>
      <Pill><Icon name="sparkles" className="h-3.5 w-3.5" /> Claim verification</Pill>
      <h1 className="mt-3 font-display text-3xl font-extrabold sm:text-4xl">Verify <span className="text-gradient">{mode === 'url' ? 'a news link' : 'text'}</span></h1>
      <p className="mt-1 text-mut">{mode === 'url'
        ? 'Paste a link to a news article. We read it, check its claims and look at the headline, the website and the date.'
        : 'Paste a headline, social post or article. English works best.'}</p>

      {!user && guest && <GuestBanner guest={guest} />}

      <div className="mt-6 inline-flex rounded-2xl bg-white/70 p-1 ring-1 ring-line" role="tablist" aria-label="What to verify">
        {[['text', 'split', 'Text'], ['url', 'link', 'News link']].map(([m, icon, label]) => (
          <button key={m} role="tab" aria-selected={mode === m} disabled={busy}
            onClick={() => { setMode(m); setErr(''); setRes(null) }}
            className={`flex items-center gap-1.5 rounded-xl px-4 py-2 text-sm font-semibold transition disabled:opacity-60 ${mode === m ? 'bg-ink text-white shadow' : 'text-slate-600 hover:text-ink'}`}>
            <Icon name={icon} className="h-4 w-4" /> {label}
          </button>
        ))}
      </div>

      {mode === 'url' ? (
        <div className="glass mt-4 rounded-3xl p-4 sm:p-5">
          <div className="flex flex-col gap-3 sm:flex-row">
            <div className="relative flex-1">
              <Icon name="link" className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input type="url" inputMode="url" className="field !pl-10" value={url} maxLength={2000} disabled={busy}
                onChange={e => setUrl(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); run() } }}
                placeholder="https://www.example.com/news/story" aria-label="News article link" />
            </div>
            <button onClick={run} disabled={busy} className="btn-primary justify-center">
              {busy ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" /> Checking…</> : <><Icon name="shield" className="h-4 w-4" /> Check link</>}
            </button>
          </div>
          <p className="mt-3 text-xs text-mut">Works with most news websites. Pages behind a login or paywall can't be read; paste the text instead.</p>
          {err && <p role="alert" className="mt-3 flex items-center gap-2 rounded-xl bg-rose-50 px-3 py-2.5 text-sm text-rose-700 ring-1 ring-rose-200">
            <Icon name="alert" className="h-4 w-4 shrink-0" />{err}</p>}
        </div>
      ) : (
      <div className="glass mt-4 rounded-3xl p-4 sm:p-5">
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
      )}

      {busy && (
        <div className="glass mt-6 animate-fade-up rounded-3xl p-6" aria-live="polite">
          <ol className="grid gap-3 sm:grid-cols-4">
            {stages.map((s, i) => (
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
      {res?.guest && res.guest.remaining === 0 && (
        <div className="glass mt-6 flex flex-wrap items-center gap-3 rounded-3xl p-5">
          <span className="min-w-0 flex-1 text-sm"><b>That was your last free check.</b> Create a free account to keep verifying and save your results.</span>
          <Link to="/signup?next=/verify" className="btn-primary text-sm">Sign up free</Link>
        </div>
      )}
      {prompt && guest && <SignUpPrompt limit={guest.limit} onClose={() => setPrompt(false)} />}
    </div>
  )
}
