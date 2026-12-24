import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import { pct, when } from './api'
import { claimsInOrder, longDate, photoMatchText, plainAnswer } from './Result.jsx'
import { verdictStyle } from './ui.jsx'

// The printed / "Save as PDF" version of a result. It is never shown on screen: when it is on the
// page, the print styles in report.css hide the app and print only this.

const KIND = { text: 'Text', url: 'News link', image: 'Image' }
const MARK = { true: 'True', false: 'False', unclear: 'Unclear' }
const TONE = {
  'Mostly supported': 'real', 'Mostly refuted': 'fake', Mixed: 'mixed', 'Partly unproven': 'mixed',
}
const MAX_TEXT = 900
const MAX_CLAIM = 320
const MAX_URL = 110

const clip = (text, n) => text.length <= n ? text : text.slice(0, n).replace(/\s+\S*$/, '') + ' …'
const fileName = text => `Verify AI report - ${text.replace(/[\\/:*?"<>|\n\r]+/g, ' ').replace(/\s+/g, ' ').trim().replace(/^(.{20,60})\s.*$/, '$1').slice(0, 60) || 'result'}`

// Numbered list of every source the report cites, each address once.
function sourceList() {
  const items = [], byUrl = new Map()
  const cite = (name, url) => {
    if (!url) return null
    if (!byUrl.has(url)) { items.push({ name: name || url, url }); byUrl.set(url, items.length) }
    return byUrl.get(url)
  }
  return { items, cite }
}

const Mark = ({ result }) => <span className={`rp-mark rp-${result}`}>{MARK[result] || MARK.unclear}</span>
const Cite = ({ n }) => n ? <sup className="rp-cite">[{n}]</sup> : null

export default function Report({ r, kind, link, created }) {
  const claims = claimsInOrder(r.claims || [])
  const text = (r.source?.type === 'image' ? [r.source.caption, r.source.text].filter(Boolean).join('\n\n') || r.text : r.text || '').trim()
  const article = r.source?.type === 'url' ? r.source : null
  const title = fileName(article?.title || text)

  // Browsers suggest the page title as the PDF's file name.
  useEffect(() => {
    let old = null
    const before = () => { if (old === null) { old = document.title; document.title = title } }
    const after = () => { if (old !== null) { document.title = old; old = null } }
    window.addEventListener('beforeprint', before)
    window.addEventListener('afterprint', after)
    return () => { after(); window.removeEventListener('beforeprint', before); window.removeEventListener('afterprint', after) }
  }, [title])

  if (!r.overall_verdict) return null
  const plain = plainAnswer(r, verdictStyle[r.overall_verdict] || verdictStyle['Not enough evidence'])
  const tone = r.answer_tone || TONE[r.overall_verdict] || 'unclear'
  const count = k => claims.filter(({ e }) => e.result === k).length

  const sources = sourceList()
  const rows = claims.map(({ claim, e }) => ({ claim, e, n: e.quote ? sources.cite(e.source, e.url) : null }))
  const checks = (r.fact_checks || []).filter(f => f.url && f.title).slice(0, 4)
    .map(f => ({ ...f, n: sources.cite(`${f.name}: ${f.title}`, f.url) }))
  const photo = r.source?.photo
  const photos = (photo?.matches || []).map(m => ({ ...m, n: sources.cite(`${m.name}: ${m.title}`, m.url) }))
  const outlets = (article?.cross_check?.reporting || []).slice(0, 5)
  // The outlets are listed in their own section, so the "Also reported by…" note would repeat them.
  const signals = (article?.signals || []).filter(s => !outlets.length || !/^Also reported by/.test(s.text))

  return createPortal(
    <article className="print-report" aria-hidden="true">
      <div className="rp-head">
        <svg viewBox="0 0 32 32" className="rp-logo"><rect width="32" height="32" rx="9" fill="#4f46e5" />
          <path d="M9 16.5l4.5 4.5L23 11.5" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" /></svg>
        <div><div className="rp-brand">Verify AI</div><div className="rp-sub">Fact-check report</div></div>
        <dl className="rp-meta">
          <div><dt>Checked</dt><dd>{when(created || Date.now() / 1000)}</dd></div>
          <div><dt>Input</dt><dd>{KIND[kind] || KIND.text}</dd></div>
        </dl>
      </div>

      <div className="rp-subject">
        <div className="rp-label">{article ? 'Article we checked' : 'What we checked'}</div>
        {article ? (
          <>
            <h1>{article.title || article.domain}</h1>
            <p className="rp-small">{[article.site || article.domain, article.published && `published ${longDate(article.published)}`].filter(Boolean).join(' · ')}</p>
            <p className="rp-url">{article.final_url || article.url || link}</p>
          </>
        ) : text.length <= 220 ? <h1>{text}</h1> : (
          <><p className="rp-text">{clip(text, MAX_TEXT)}</p>
            {text.length > MAX_TEXT && <p className="rp-small">Shortened here. The whole text was checked.</p>}</>
        )}
      </div>

      <div className={`rp-verdict rp-v-${tone}`}>
        <div className="rp-verdict-main">
          <div className="rp-label">{photo && !photo.matches?.some(m => m.same_story) ? 'Our answer about the words' : 'Our answer'}</div>
          <div className="rp-answer">{plain.answer}</div>
          <p>{plain.summary}</p>
        </div>
        {claims.length > 0 && (
          <div className="rp-counts">
            {['true', 'false', 'unclear'].map(k => <div key={k}><b>{count(k)}</b><span>{MARK[k]}</span></div>)}
          </div>
        )}
      </div>

      <p className="rp-note">Checked automatically, so it can contain mistakes, and facts can change after the date above.
        For important decisions, read the sources yourself. Made with Verify AI ({window.location.host}).</p>

      {photo && (
        <section>
          <h2>The photo</h2>
          {photos.length > 0
            ? <ul className="rp-list">{photos.map((m, i) => <li key={i}>{photoMatchText(m)}: {m.title}<Cite n={m.n} /></li>)}</ul>
            : <p>{photo.searched ? "Not found in our library of fact-checked photos. That doesn't mean it is genuine." : "We couldn't look for the photo when this was checked."}</p>}
        </section>
      )}

      {signals.length > 0 && (
        <section>
          <h2>About the article</h2>
          <ul className="rp-list">{signals.map((s, i) => <li key={i}>{s.text}</li>)}</ul>
        </section>
      )}

      {rows.length > 0 && (
        <section>
          <h2>Statement by statement</h2>
          <ol className="rp-claims">
            {rows.map(({ claim, e, n }, i) => (
              <li key={i}>
                <Mark result={e.result} />
                <div>
                  <p className="rp-claim">{clip(claim.claim, MAX_CLAIM)}</p>
                  <p className="rp-why">{e.why.replace(/ Please try again in a minute\.$/, '')}<Cite n={n} />
                    {e.result !== 'unclear' && Number.isFinite(claim.confidence) && <span className="rp-small"> Confidence {pct(claim.confidence)}.</span>}</p>
                  {e.quote && <blockquote>&ldquo;{e.quote}&rdquo;</blockquote>}
                </div>
              </li>
            ))}
          </ol>
        </section>
      )}

      {checks.length > 0 && (
        <section>
          <h2>What fact-checkers say</h2>
          <ul className="rp-list">{checks.map((f, i) => (
            <li key={i}><b>{f.name.replace(' Fact Check', '')}</b>{f.verdict === 'false' ? ' (found false)' : f.verdict === 'true' ? ' (found true)' : ''}: {f.title}<Cite n={f.n} /></li>
          ))}</ul>
        </section>
      )}

      {outlets.length > 0 && (
        <section>
          <h2>Other trusted outlets reporting this</h2>
          <ul className="rp-list">{outlets.map((o, i) => <li key={i}><b>{o.name}</b>: <a href={o.url}>{o.title}</a></li>)}</ul>
        </section>
      )}

      {sources.items.length > 0 && (
        <section>
          <h2>Sources</h2>
          <ol className="rp-sources">{sources.items.map((s, i) => (
            <li key={s.url}><span>[{i + 1}]</span><div>{s.name} · <a href={s.url}>{showUrl(s.url)}</a></div></li>
          ))}</ol>
        </section>
      )}
    </article>,
    document.body,
  )
}

// Readable addresses (Eiffel_Tower_(Paris) rather than %28Paris%29). Very long ones, such as Google
// News links, are no use on paper, so only the site is shown; the link itself still works in the PDF.
function showUrl(url) {
  let shown = url
  try { const d = decodeURI(url); if (!/\s/.test(d)) shown = d } catch { /* keep the address as it is */ }
  if (shown.length <= MAX_URL) return shown
  try { return `Open on ${new URL(url).hostname.replace(/^www\./, '')}` } catch { return clip(shown, MAX_URL) }
}
