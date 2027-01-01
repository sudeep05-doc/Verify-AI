import { useEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import { Link } from 'react-router-dom'
import { Icon } from './ui.jsx'

export function GuestBanner({ guest }) {
  const left = guest.remaining
  return (
    <div className="mt-5 flex flex-wrap items-center gap-3 rounded-2xl bg-indigo-50/80 px-4 py-3 text-sm ring-1 ring-indigo-100">
      <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-gradient-brand text-white"><Icon name="shield" className="h-4 w-4" /></span>
      <span className="min-w-0 grow basis-56 text-slate-700">
        <b className="text-ink">Guest mode:</b>{' '}
        {guest.paused
          ? <>Free guest checks are paused right now. Create a free account or log in to verify.</>
          : left > 0
          ? <>{left} of {guest.limit} free checks left. Create a free account for unlimited checks and a saved history.</>
          : <>You've used your {guest.limit} free checks. Create a free account or log in to keep verifying.</>}
      </span>
      <span className="flex gap-2 max-sm:w-full max-sm:*:flex-1 max-sm:*:justify-center max-sm:*:text-center">
        <Link to="/login?next=/verify" className="rounded-lg px-3 py-1.5 font-semibold text-slate-700 hover:bg-white">Log in</Link>
        <Link to="/signup?next=/verify" className="btn-primary !px-3 !py-1.5 text-sm">Sign up free</Link>
      </span>
    </div>
  )
}

export function SignUpPrompt({ limit, onClose, next = '/verify' }) {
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
          {['Unlimited fact checks', 'Check text, news links and images', 'Your checks saved in History'].map(t => (
            <li key={t} className="flex items-center gap-2"><Icon name="check" className="h-4 w-4 shrink-0 text-emerald-500" />{t}</li>
          ))}
        </ul>
        <div className="mt-6 grid gap-2">
          <Link ref={firstButton} to={`/signup?next=${next}`} className="btn-primary justify-center">Create free account</Link>
          <Link to={`/login?next=${next}`} className="btn-ghost justify-center">I already have an account</Link>
        </div>
        <button onClick={onClose} className="mt-3 text-sm font-medium text-mut hover:text-ink">Maybe later</button>
      </div>
    </div>,
    document.body,
  )
}
