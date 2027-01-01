import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { CHAT_STORE as STORE, useAuth } from '../auth.jsx'
import ResultActions from '../Actions.jsx'
import { GuestBanner, SignUpPrompt } from '../Guest.jsx'
import { photoInfo } from '../photoInfo.js'
import { loadImage, thumbnail } from '../picture.js'
import Report from '../Report.jsx'
import Result from '../Result.jsx'
import { AnswerChip, Icon, Pill } from '../ui.jsx'

const MAX = 8000
const MAX_CAPTION = 2000
const LONG = 220      // from here on a text is an article or post, and its full report opens by itself
const KEEP = 30
const WAYS = [
  { icon: 'split', title: 'Ask or type a claim', text: 'A question, or something you heard.' },
  { icon: 'link', title: 'Paste a post or news link', text: 'You get a full report, claim by claim.' },
  { icon: 'image', title: 'Add an image', text: 'A forwarded photo or a screenshot.' },
]
const EXAMPLES = ['Is the Earth larger than the Sun?', 'Bats are blind.', 'How tall is the Eiffel Tower?', 'The Great Wall of China is visible from the Moon.']
const STEPS = {
  think: ['Reading your message'],
  check: ['Looking for evidence', 'Comparing what the sources say'],
  text: ['Splitting the text into claims', 'Searching Wikipedia and news', 'Comparing each claim with the evidence', 'Building the report'],
  link: ['Reading the article', 'Searching Wikipedia and news', 'Comparing each claim with the evidence', 'Building the report'],
  image: ['Reading the image and looking for the photo', 'Searching Wikipedia and news', 'Comparing the words with the evidence', 'Building the report'],
  write: ['Explaining what I found'],
}
const FULL = { text: 'Here is the full report on your text.', link: 'Here is the full report on this article.', image: 'Here is the full report on your image.' }

// The conversation lives in this browser tab only; the server never stores it.
// A page closed while an explanation was being written shows the short summary instead.
const load = () => {
  try {
    return (JSON.parse(sessionStorage.getItem(STORE)) || [])
      .map(m => (m.writing ? { ...m, writing: false, text: m.result?.plain?.summary || '' } : m))
  } catch { return [] }
}
const save = messages => { try { sessionStorage.setItem(STORE, JSON.stringify(messages.slice(-KEEP))) } catch { /* storage full or blocked */ } }
let count = 0
const newId = () => `${Date.now()}-${count++}`

function proofOf(r) {
  if (r.closest) return r.closest
  const told = (r.claims || []).map(c => c.explanation).find(e => e?.quote)
  if (told) return { quote: told.quote, url: told.url, source: told.source, closest: told.closest }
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
  const [open, setOpen] = useState(!!m.full)
  const r = m.result
  const proof = r && !m.full && proofOf(r)
  return (
    <div>
      <div className="flex gap-3">
        <span className="mt-1 grid h-8 w-8 shrink-0 place-items-center rounded-xl bg-gradient-brand text-white"><Icon name="shield" className="h-4 w-4" /></span>
        <div className={`min-w-0 flex-1 rounded-3xl rounded-tl-lg p-4 ring-1 ${m.error ? 'bg-rose-50 text-rose-800 ring-rose-200' : 'bg-white/90 ring-line'}`}>
          {r && !r.question && <div className="mb-2 flex flex-wrap items-center gap-2">
            <AnswerChip answer={r.answer} tone={r.answer_tone} />
            {m.checked && <span className="min-w-0 text-sm text-mut">Checked: &ldquo;{m.checked}&rdquo;</span>}
          </div>}
          {m.about && <p className="mb-1 text-sm text-mut">&ldquo;{m.about}&rdquo;</p>}
          {r?.reply && <p className="mb-1 font-semibold leading-7 text-ink">{r.reply}</p>}
          {m.writing ? <p className="animate-pulse leading-7 text-mut">{STEPS.write[0]}…</p> : <p className="leading-7 break-words whitespace-pre-wrap">{m.text}</p>}
          {proof && <Proof proof={proof} label={r.closest || proof.closest ? 'The closest thing I found' : 'Evidence'} />}
          {(r?.claims?.length > 0 || m.full) && <button onClick={() => setOpen(!open)} aria-expanded={open}
            className="mt-3 inline-flex items-center gap-1 text-sm font-semibold text-brand hover:underline">
            {open ? 'Hide full report' : 'See full report'} <Icon name="chevron" className={`h-4 w-4 transition ${open ? 'rotate-180' : ''}`} />
          </button>}
          {r && <ResultActions r={r} compact />}
        </div>
      </div>
      {open && r && <div className="-mt-4"><Result r={r} actions={false} /></div>}
    </div>
  )
}

function Said({ m }) {
  return (
    <div className="flex flex-col items-end gap-2">
      {m.picture && <img src={m.picture} alt="The image you sent" className="max-h-56 max-w-[70%] rounded-3xl rounded-br-lg bg-white object-contain ring-1 ring-line" />}
      {m.text && <p className={`max-w-[85%] overflow-y-auto rounded-3xl rounded-br-lg bg-ink px-4 py-3 leading-7 break-words whitespace-pre-wrap text-white ${m.text.length > 600 ? 'max-h-72' : ''}`}>{m.text}</p>}
    </div>
  )
}

function Working({ step, checking }) {
  const [at, setAt] = useState(0)
  useEffect(() => {
    setAt(0)
    const t = setInterval(() => setAt(n => n + 1), 3000)
    return () => clearInterval(t)
  }, [step])
  return (
    <div className="flex items-center gap-3 text-sm text-mut">
      <span className="grid h-8 w-8 shrink-0 animate-pulse place-items-center rounded-xl bg-gradient-brand text-white"><Icon name="shield" className="h-4 w-4" /></span>
      <span className="min-w-0 break-words">{STEPS[step][Math.min(at, STEPS[step].length - 1)]}{checking && <>: &ldquo;{checking.slice(0, 140)}&rdquo;</>}…</span>
    </div>
  )
}

export default function Verify() {
  const { user, setUser } = useAuth()
  const [messages, setMessages] = useState(load), [text, setText] = useState('')
  const [image, setImage] = useState(null)        // { picture, info }
  const [note, setNote] = useState(''), [over, setOver] = useState(false)
  const [step, setStep] = useState(''), [checking, setChecking] = useState('')
  const [guest, setGuest] = useState(null), [prompt, setPrompt] = useState(false)
  const list = useRef(null), end = useRef(null), box = useRef(null), picker = useRef(null), alive = useRef(true), seen = useRef(messages.length)
  const busy = !!step
  const limit = image ? MAX_CAPTION : MAX

  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => { save(messages) }, [messages])
  const who = useRef(user)
  useEffect(() => {
    if (who.current && !user) { setMessages([]); setText(''); setImage(null) }   // logged out
    who.current = user
  }, [user])
  useEffect(() => {
    if (!messages.length && !step) return
    const last = messages[messages.length - 1], fresh = messages.length !== seen.current
    seen.current = messages.length
    // A full report is read from its top; anything else from the end of the conversation.
    if (last?.full) { if (fresh) list.current?.lastElementChild?.previousElementSibling?.scrollIntoView({ behavior: 'smooth', block: 'start' }); return }
    end.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, step])
  useEffect(() => {
    if (user) { setGuest(null); return }
    api('/guest').then(setGuest).catch(() => {})
  }, [user])
  useEffect(() => {      // the box grows with what is typed
    const el = box.current
    if (el) { el.style.height = 'auto'; el.style.height = text ? `${Math.min(el.scrollHeight + 2, 200)}px` : '' }
  }, [text])

  const take = async file => {
    if (!file || busy) return
    setNote('')
    try {
      const picture = await loadImage(file)
      setImage({ picture, info: photoInfo(await file.arrayBuffer()) })   // read before shrinking, which removes the hidden data
      setText(t => t.slice(0, MAX_CAPTION))
      box.current?.focus({ preventScroll: true })
    } catch (x) { setNote(x.message) }
  }
  useEffect(() => {
    const onPaste = e => {
      const file = [...(e.clipboardData?.files || [])].find(f => f.type.startsWith('image/'))
      if (file && !e.clipboardData.getData('text/plain')) { e.preventDefault(); take(file) }
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  })

  const put = m => { if (alive.current) setMessages(all => [...all, { id: newId(), ...m }].slice(-KEEP)) }
  const spend = r => { if (r.guest) setGuest(r.guest); return r.guest ? r.guest.remaining : null }
  const OUT = 'Your free checks are used up. Create a free account to keep checking.'

  const checkImage = async (sent, caption) => {
    setStep('image')
    const r = await api('/verify', 'POST', { image: sent.picture, caption: caption || null, photo_info: sent.info })
    spend(r)
    put({ role: 'assistant', text: FULL.image, result: r, full: true })
  }

  const checkMessage = async message => {
    let last = [...messages].reverse().find(m => m.result)?.result
    const said = [...messages]      // what was said so far, also while a message with several questions is answered
    let left = guest ? guest.remaining : null
    // False when the rest of the message shouldn't be tried.
    const reply = async (message, about = '') => {
      const add = m => {
        const id = newId()
        said.push({ role: 'user', text: message }, { role: 'assistant', ...m })
        if (m.result) last = m.result
        put({ role: 'assistant', about, ...m, id })
        return id
      }
      const turns = said.slice(-6).map(m => ({ role: m.role, text: (m.checked || m.result?.reply || m.text || '').slice(0, 600) }))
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
      if (left !== null && left <= 0) { setPrompt(true); add({ text: OUT }); return false }
      const full = plan.kind === 'link' ? 'link' : plan.kind === 'claim' && plan.statement.length >= LONG ? 'text' : ''
      setStep(full || 'check'); setChecking(plan.kind === 'claim' && !full ? plan.statement : '')
      const r = await api('/verify', 'POST', plan.kind === 'link' ? { url: plan.statement }
        : { text: plan.statement, chat: true, question: plan.kind === 'question' ? (plan.question || message).slice(0, 500) : null })
      left = spend(r) ?? left
      if (full) { add({ text: FULL[full], result: r, full: true }); return }
      // The answer shows at once; its explanation follows a few seconds later.
      const id = add({ text: '', writing: true, result: r, checked: plan.kind === 'claim' && plan.statement.length < 200 ? plan.statement : '' })
      setStep('write')
      const told = await explain(r).catch(() => null)
      const words = told?.text || r.plain?.summary || ''
      said[said.length - 1].text = words
      if (alive.current) setMessages(all => all.map(m => (m.id === id ? { ...m, text: words, writing: false } : m)))
    }
    await reply(message)
  }

  const send = async given => {
    const message = (given ?? text).trim(), sent = given ? null : image
    if ((!message && !sent) || busy) return
    setNote('')
    if (sent && guest && guest.remaining <= 0) return setPrompt(true)
    setStep(sent ? 'image' : 'think'); setChecking('')
    put({ role: 'user', text: message, picture: sent ? await thumbnail(sent.picture) : undefined })
    if (given == null) { setText(''); setImage(null) }
    try {
      await (sent ? checkImage(sent, message) : checkMessage(message))
    } catch (x) {
      if (x.status === 403 && !user) { setGuest(g => g && { ...g, remaining: 0, used: g.limit }); setPrompt(true) }
      if (x.status === 401) setUser(null)
      if (alive.current) {
        put({ role: 'assistant', text: x.message, error: true })
        if (given == null) { setText(t => t || message); setImage(now => now || sent) }     // nothing has to be typed or chosen again
      }
    } finally {
      if (alive.current) { setStep(''); setChecking(''); box.current?.focus({ preventScroll: true }) }
    }
  }
  const onKey = e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send() } }
  const drop = e => { e.preventDefault(); setOver(false); take(e.dataTransfer.files?.[0]) }
  const printed = [...messages].reverse().find(m => m.result && !m.result.question)?.result

  return (
    <div className="mx-auto max-w-3xl" onDragOver={e => { if ([...e.dataTransfer.types].includes('Files')) { e.preventDefault(); setOver(true) } }}
      onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget)) setOver(false) }} onDrop={drop}>
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <Pill>Claim verification</Pill>
          <h1 className="mt-3 font-display text-3xl font-extrabold sm:text-4xl">Check it with <span className="text-accent">Verify AI</span></h1>
        </div>
        {messages.length > 0 && <button onClick={() => { setMessages([]); setNote(''); window.scrollTo({ top: 0 }); box.current?.focus({ preventScroll: true }) }} disabled={busy} className="btn-ghost !px-3 !py-1.5 text-sm">New chat</button>}
      </div>
      <p className="mt-1 text-mut">Ask a question, or send a claim, a post, a news link or an image. Answers come from evidence, and you can open every source.</p>
      {!user && guest && <GuestBanner guest={guest} />}

      <div ref={list} className="mt-6 space-y-5" aria-live="polite">
        {!messages.length && !busy && (
          <div className="glass rounded-3xl p-5">
            <ul className="grid gap-3 sm:grid-cols-3">
              {WAYS.map(way => (
                <li key={way.title} className="flex gap-3 rounded-2xl bg-white/80 p-3 ring-1 ring-line sm:flex-col">
                  <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-gradient-brand text-white"><Icon name={way.icon} className="h-4 w-4" /></span>
                  <span><span className="block font-semibold">{way.title}</span><span className="block text-sm text-mut">{way.text}</span></span>
                </li>
              ))}
            </ul>
            <p className="mt-5 text-sm text-mut">Try an example:</p>
            <div className="mt-2 flex flex-wrap gap-2">
              {EXAMPLES.map(example => <button key={example} onClick={() => send(example)}
                className="rounded-full bg-white/80 px-3.5 py-2 text-left text-sm font-medium text-slate-700 ring-1 ring-line transition hover:text-brand hover:ring-indigo-200">{example}</button>)}
            </div>
          </div>
        )}
        {messages.map((m, i) => <div key={m.id ?? i} className="scroll-mt-28">{m.role === 'user' ? <Said m={m} /> : <Answer m={m} />}</div>)}
        {busy && step !== 'write' && <Working step={step} checking={checking} />}
        {step === 'write' && !messages[messages.length - 1]?.writing && <Working step={step} />}
        <div ref={end} className="scroll-mb-44" />
      </div>

      <div className="no-print sticky bottom-4 z-10 mt-6">
        <div className={`rounded-3xl border bg-white/95 p-2 shadow-lg backdrop-blur ${over ? 'border-indigo-400 ring-4 ring-indigo-100' : 'border-white'}`}>
          {note && <p role="alert" className="mb-2 flex items-center gap-2 rounded-2xl bg-rose-50 px-3 py-2 text-sm text-rose-700 ring-1 ring-rose-200">
            <Icon name="alert" className="h-4 w-4 shrink-0" /><span className="min-w-0 flex-1">{note}</span>
            <button onClick={() => setNote('')} aria-label="Close message"><Icon name="close" className="h-4 w-4" /></button></p>}
          {image && (
            <div className="relative mb-2 ml-1 inline-block">
              <img src={image.picture} alt="The image you chose to check" className="max-h-28 max-w-48 rounded-2xl bg-slate-50 object-contain ring-1 ring-line" />
              <button onClick={() => setImage(null)} disabled={busy} aria-label="Remove image"
                className="absolute -top-2 -right-2 grid h-7 w-7 place-items-center rounded-full bg-white text-slate-600 shadow-md ring-1 ring-line hover:text-ink"><Icon name="close" className="h-3.5 w-3.5" /></button>
            </div>
          )}
          <div className="flex items-end gap-2">
            <button onClick={() => picker.current?.click()} disabled={busy} aria-label="Add an image" title="Add an image"
              className="grid h-12 w-11 shrink-0 place-items-center rounded-2xl text-slate-500 transition hover:bg-indigo-50 hover:text-brand disabled:opacity-50"><Icon name="image" className="h-5 w-5" /></button>
            <input ref={picker} type="file" accept="image/png,image/jpeg,image/webp,image/gif" className="hidden" tabIndex={-1}
              onChange={e => { take(e.target.files?.[0]); e.target.value = '' }} />
            <textarea ref={box} rows={1} value={text} maxLength={limit} onChange={e => setText(e.target.value)} onKeyDown={onKey}
              placeholder={image ? 'Caption (optional)' : 'Ask or paste here'} aria-label={image ? 'What the post with this image says' : 'Your message'}
              className="field min-h-12 flex-1 resize-none !rounded-2xl" />
            <button onClick={() => send()} disabled={busy || (!text.trim() && !image)} aria-label="Send" className="btn-primary h-12 w-12 shrink-0 justify-center !p-0">
              <Icon name="up" className="h-5 w-5" /></button>
          </div>
          <p className="px-2 pt-2 pb-1 text-center text-xs text-mut">{text.length >= limit
            ? `That's the limit of ${limit.toLocaleString()} characters. Anything after it was left out.`
            : over ? 'Drop the image here.'
            : image ? "We check the words and look for the photo among fact-checked ones. We can't tell if a picture is real, edited or AI-made. The image isn't stored."
            : 'Evidence decides the answer, but it can still be wrong, so open the source.'}</p>
        </div>
      </div>
      {printed && <Report r={printed} kind={printed.source?.type || 'text'} created={printed.created} />}
      {prompt && guest && <SignUpPrompt limit={guest.limit} onClose={() => setPrompt(false)} />}
    </div>
  )
}
