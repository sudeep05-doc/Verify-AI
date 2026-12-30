import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { CHAT_STORE as STORE, useAuth } from '../auth.jsx'
import Result from '../Result.jsx'
import { AnswerChip, Icon, Pill } from '../ui.jsx'
import { SignUpPrompt } from './Verify.jsx'

const MAX = 8000
const KEEP = 30
const EXAMPLES = ['Is the Earth larger than the Sun?', 'Einstein invented the telephone, right?', 'How tall is the Eiffel Tower?']
const STEPS = { think: 'Reading your message', check: 'Looking for evidence', write: 'Explaining what I found' }

// The conversation lives in this browser tab only; the server never stores it.
const load = () => { try { return JSON.parse(sessionStorage.getItem(STORE)) || [] } catch { return [] } }
const save = messages => { try { sessionStorage.setItem(STORE, JSON.stringify(messages.slice(-KEEP))) } catch { /* storage full or blocked */ } }

function proofOf(r) {
  if (r.closest) return r.closest
  const told = (r.claims || []).map(c => c.explanation).find(e => e?.quote)
  if (told) return { quote: told.quote, url: told.url, source: told.source }
  const check = (r.fact_checks || []).find(f => f.title && f.url)
  return check ? { quote: check.title, url: check.url, source: check.name } : null
}

function Proof({ proof, label }) {
  return (
    <blockquote className="mt-3 rounded-2xl bg-slate-50 p-3 text-sm leading-6 text-slate-600 ring-1 ring-line">
      <span className="block text-xs font-semibold text-mut not-italic">{label}</span>
      &ldquo;{proof.quote}&rdquo;{' '}
      {proof.url && <a href={proof.url} target="_blank" rel="noopener noreferrer"
        className="inline-flex items-center gap-1 font-semibold text-brand hover:underline">{proof.source} <Icon name="link" className="h-3.5 w-3.5" /></a>}
    </blockquote>
  )
}

function Answer({ m }) {
  const [open, setOpen] = useState(false)
  const r = m.result
  const proof = r && proofOf(r)
  return (
    <div className="flex gap-3">
      <span className="mt-1 grid h-8 w-8 shrink-0 place-items-center rounded-xl bg-gradient-brand text-white"><Icon name="shield" className="h-4 w-4" /></span>
      <div className="min-w-0 flex-1">
        <div className={`rounded-3xl rounded-tl-lg p-4 ring-1 ${m.error ? 'bg-rose-50 text-rose-800 ring-rose-200' : 'bg-white/90 ring-line'}`}>
          {r && !r.question && <div className="mb-2 flex flex-wrap items-center gap-2">
            <AnswerChip answer={r.answer} tone={r.answer_tone} />
            {m.checked && <span className="min-w-0 text-sm text-mut">Checked: &ldquo;{m.checked}&rdquo;</span>}
          </div>}
          {m.about && <p className="mb-1 text-sm text-mut">&ldquo;{m.about}&rdquo;</p>}
          {r?.reply && <p className="mb-1 font-semibold leading-7 text-ink">{r.reply}</p>}
          <p className="leading-7 whitespace-pre-wrap">{m.text}</p>
          {proof && <Proof proof={proof} label={r.closest ? 'The closest thing I found' : 'Evidence'} />}
          {r?.claims?.length > 0 && <button onClick={() => setOpen(!open)} aria-expanded={open}
            className="mt-3 inline-flex items-center gap-1 text-sm font-semibold text-brand hover:underline">
            {open ? 'Hide full result' : 'See full result'} <Icon name="chevron" className={`h-4 w-4 transition ${open ? 'rotate-180' : ''}`} />
          </button>}
        </div>
        {open && <Result r={r} />}
      </div>
    </div>
  )
}

export default function Chat() {
  const { user, setUser } = useAuth()
  const [messages, setMessages] = useState(load), [text, setText] = useState('')
  const [step, setStep] = useState(''), [checking, setChecking] = useState('')
  const [guest, setGuest] = useState(null), [prompt, setPrompt] = useState(false)
  const end = useRef(null), box = useRef(null), alive = useRef(true)
  const busy = !!step

  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => { save(messages) }, [messages])
  const who = useRef(user)
  useEffect(() => {
    if (who.current && !user) setMessages([])   // logged out
    who.current = user
  }, [user])
  useEffect(() => { if (messages.length || step) end.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [messages, step])
  useEffect(() => {
    if (user) { setGuest(null); return }
    api('/guest').then(setGuest).catch(() => {})
  }, [user])

  const send = async given => {
    const message = (given ?? text).trim()
    if (!message || busy) return
    let last = [...messages].reverse().find(m => m.result)?.result
    const said = [...messages]      // what was said so far, also while a message with several questions is answered
    setMessages(list => [...list, { role: 'user', text: message }].slice(-KEEP))
    setText('')
    let left = guest ? guest.remaining : null
    // False when the rest of the message shouldn't be tried.
    const reply = async (message, about = '') => {
      const add = m => {
        said.push({ role: 'user', text: message }, { role: 'assistant', ...m })
        if (m.result) last = m.result
        if (alive.current) setMessages(list => [...list, { role: 'assistant', about, ...m }].slice(-KEEP))
      }
      const turns = said.slice(-6).map(m => ({ role: m.role, text: (m.checked || m.result?.reply || m.text).slice(0, 600) }))
      setStep('think'); setChecking('')
      const plan = await api('/chat/understand', 'POST', { message, turns, has_result: !!last })
      if (plan.kind === 'several' && !about) {
        for (const part of plan.parts) if (await reply(part, part) === false) break
        return
      }
      if (plan.kind === 'say') { add({ text: plan.reply }); return }
      const explain = r => api('/chat/explain', 'POST', { check_id: r.id ?? null, result_key: r.result_key ?? null, question: plan.kind === 'followup' ? message.slice(0, 500) : '' })
      if (plan.kind === 'followup') {
        setStep('write')
        add({ text: (await explain(last)).text })
        return
      }
      if (left !== null && left <= 0) { setPrompt(true); add({ text: 'Your free checks are used up. Create a free account to keep checking.' }); return false }
      setStep('check'); setChecking(plan.kind === 'claim' ? plan.statement : '')
      const r = await api('/verify', 'POST', plan.kind === 'link' ? { url: plan.statement }
        : { text: plan.statement, chat: true, question: plan.kind === 'question' ? (plan.question || message).slice(0, 500) : null })
      if (r.guest) { setGuest(r.guest); left = r.guest.remaining }
      setStep('write')
      const told = await explain(r).catch(() => ({ text: r.plain?.summary || '' }))
      add({ text: told.text, result: r, checked: plan.kind === 'claim' && plan.statement.length < 200 ? plan.statement : '' })
    }
    try {
      await reply(message)
    } catch (x) {
      if (x.status === 403 && !user) { setGuest(g => g && { ...g, remaining: 0 }); setPrompt(true) }
      if (x.status === 401) setUser(null)
      if (alive.current) setMessages(list => [...list, { role: 'assistant', text: x.message, error: true }].slice(-KEEP))
    } finally {
      if (alive.current) { setStep(''); setChecking(''); box.current?.focus() }
    }
  }
  const onKey = e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send() } }

  return (
    <div className="mx-auto max-w-3xl">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <Pill>Chat</Pill>
          <h1 className="mt-3 font-display text-3xl font-extrabold sm:text-4xl">Ask <span className="text-accent">Verify AI</span></h1>
        </div>
        {messages.length > 0 && <button onClick={() => { setMessages([]); window.scrollTo({ top: 0 }); box.current?.focus({ preventScroll: true }) }} disabled={busy} className="btn-ghost !px-3 !py-1.5 text-sm">New chat</button>}
      </div>
      <p className="mt-1 text-mut">Ask about a fact, or paste a claim or news link. Answers come from evidence, and you can open every source.</p>
      {!user && guest && !guest.paused && <p className="mt-2 text-sm text-mut">{guest.remaining} of {guest.limit} free checks left.</p>}

      <div className="mt-6 space-y-5" aria-live="polite">
        {!messages.length && !busy && (
          <div className="glass rounded-3xl p-5">
            <p className="font-semibold">Try one of these</p>
            <div className="mt-3 flex flex-wrap gap-2">
              {EXAMPLES.map(example => <button key={example} onClick={() => send(example)}
                className="rounded-full bg-white/80 px-3.5 py-2 text-left text-sm font-medium text-slate-700 ring-1 ring-line transition hover:text-brand hover:ring-indigo-200">{example}</button>)}
            </div>
          </div>
        )}
        {messages.map((m, i) => m.role === 'user'
          ? <div key={i} className="flex justify-end"><p className="max-w-[85%] rounded-3xl rounded-br-lg bg-ink px-4 py-3 leading-7 break-words whitespace-pre-wrap text-white">{m.text}</p></div>
          : <Answer key={i} m={m} />)}
        {busy && (
          <div className="flex items-center gap-3 text-sm text-mut">
            <span className="grid h-8 w-8 shrink-0 animate-pulse place-items-center rounded-xl bg-gradient-brand text-white"><Icon name="shield" className="h-4 w-4" /></span>
            <span className="min-w-0">{STEPS[step]}{checking && <>: &ldquo;{checking.slice(0, 140)}&rdquo;</>}…</span>
          </div>
        )}
        <div ref={end} className="scroll-mb-44" />
      </div>

      <div className="sticky bottom-4 z-10 mt-6">
        <div className="rounded-3xl border border-white bg-white/95 p-2 shadow-lg backdrop-blur">
          <div className="flex items-end gap-2">
          <textarea ref={box} rows={1} value={text} maxLength={MAX} onChange={e => setText(e.target.value)} onKeyDown={onKey}
            placeholder="Ask, or paste a claim or link" aria-label="Your message"
            className="field max-h-40 min-h-11 flex-1 resize-none !rounded-2xl" />
          <button onClick={() => send()} disabled={busy || !text.trim()} aria-label="Send" className="btn-primary h-11 w-11 shrink-0 justify-center !p-0">
            <Icon name="up" className="h-5 w-5" /></button>
          </div>
          <p className="px-2 pt-2 pb-1 text-center text-xs text-mut">The AI writes the wording, and evidence decides the answer. It can still make mistakes, so open the source.</p>
        </div>
      </div>
      {prompt && guest && <SignUpPrompt limit={guest.limit} onClose={() => setPrompt(false)} next="/chat" />}
    </div>
  )
}
