import { pct, tone } from './api'

const labelTone = label => {
  if (label === 'SUPPORTS') return 'bg-green-100 text-green-800'
  if (label === 'REFUTES') return 'bg-red-100 text-red-800'
  if (label === 'CONFLICTING') return 'bg-orange-100 text-orange-800'
  return 'bg-yellow-100 text-yellow-800'
}

// "4 of 5 claims supported" from claim_counts, or from the labels for older stored results.
const verdictSummary = r => {
  if (r.verdict_summary) return r.verdict_summary
  const claims = r.claims || []
  if (!claims.length) return null
  const supported = claims.filter(c => c.label === 'SUPPORTS').length
  return `${supported} of ${claims.length} claim${claims.length === 1 ? '' : 's'} supported`
}

export default function Result({ r }) {
  const wordCount = (r.text || '').trim().split(/\s+/).filter(Boolean).length
  const risk = wordCount >= 60 ? (r.style_risk ?? r.probability) : null
  const hasStyleRisk = Number.isFinite(risk)
  const pin = hasStyleRisk ? Math.min(98, Math.max(2, risk * 100)) : 0
  return (
    <section className="mt-7 border-t-2 border-ink pt-5">
      {r.overall_verdict ? (
        <>
          <h2 className="font-serif text-3xl font-bold">{r.overall_verdict}</h2>
          {verdictSummary(r) && <p className="mt-1 font-semibold">{verdictSummary(r)}</p>}
          <p className="mt-1 text-sm text-mut">Evidence-based verdict across the extracted claims.</p>
          <div className="mt-5 space-y-3">
            {r.claims.map((claim, i) => (
              <article key={`${claim.claim}-${i}`} className="rounded border border-line bg-white p-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <p className="min-w-0 flex-1 font-medium">{claim.claim}</p>
                  <span className={`shrink-0 rounded px-2 py-1 text-xs font-bold ${labelTone(claim.label)}`}>
                    {claim.label}
                  </span>
                </div>
                {claim.evidence_status === 'none' ? (
                  <p className="mt-1 text-xs text-mut">
                    No evidence could be retrieved (source error or no match).
                  </p>
                ) : ['NOT ENOUGH INFO', 'UNCONFIRMED'].includes(claim.label) ? (
                  <p className="mt-1 text-xs text-mut">
                    {claim.label === 'UNCONFIRMED'
                      ? 'No credible event reports found; retrieved passages are shown below.'
                      : 'Evidence was found, but it was neutral.'}
                  </p>
                ) : claim.label === 'CONFLICTING' ? (
                  <p className="mt-1 text-xs text-mut">
                    Sources disagree: some passages support this claim and others contradict it.
                  </p>
                ) : (
                  <p className="mt-1 text-xs text-mut">Confidence {pct(claim.confidence)}</p>
                )}
                {claim.reason && <p className="mt-1 text-xs text-mut">{claim.reason}</p>}
                {claim.normalized_claim && claim.normalized_claim !== claim.claim && (
                  <p className="mt-1 text-xs text-mut">Lookup query: {claim.normalized_claim}</p>
                )}
                <details className="mt-3" open={['NOT ENOUGH INFO', 'UNCONFIRMED'].includes(claim.label)}>
                  <summary className="cursor-pointer text-sm font-semibold underline">
                    Evidence ({claim.evidence.length})
                  </summary>
                  {claim.evidence.length ? (
                    <div className="mt-2 space-y-2">
                      {claim.evidence.map((item, evidenceIndex) => (
                        <div key={`${item.url}-${evidenceIndex}`} className="rounded bg-paper p-3 text-sm">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div>
                              <b>{item.source}</b>
                              {item.source.startsWith('GDELT:') && (
                                <span className="ml-1 text-mut">
                                  via <a className="underline" href="https://www.gdeltproject.org/"
                                    target="_blank" rel="noopener noreferrer">GDELT Project</a>
                                </span>
                              )}
                            </div>
                            <span className={`rounded px-2 py-0.5 text-xs font-semibold ${labelTone(item.stance)}`}>
                              {item.stance}
                            </span>
                          </div>
                          <p className="mt-1 whitespace-pre-wrap">{item.snippet}</p>
                          <a className="mt-1 inline-block font-semibold underline" href={item.url}
                            target="_blank" rel="noopener noreferrer">Open source</a>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="mt-2 text-sm text-mut">
                      {claim.evidence_status === 'none'
                        ? 'No evidence could be retrieved (source error or no match).'
                        : 'No supporting or contradicting evidence found.'}
                    </p>
                  )}
                </details>
              </article>
            ))}
          </div>
        </>
      ) : null}

      {hasStyleRisk && (
        <details className="mt-4">
          <summary className="cursor-pointer text-sm font-semibold underline">
            Writing-style classifier details (experimental, not a factual verdict)
          </summary>
          <p className="mb-4 mt-2 text-sm text-mut">
            <span className={`font-semibold ${tone(risk)}`}>{r.verdict}</span>
            {' '}— writing-style risk {pct(risk)}. Experimental, not a factual verdict.
          </p>
          <div className="relative mb-1 mt-5 h-2.5 rounded-full"
            style={{ background: 'linear-gradient(90deg,#1f7a4d,#e0b43a 50%,#b8322a)' }}>
            <i className="absolute -top-1 h-5 w-1 -translate-x-0.5 rounded bg-ink" style={{ left: pin + '%' }} />
          </div>
          <div className="flex justify-between text-sm text-mut"><span>Low</span><span>Medium</span><span>High</span></div>
          <div className="my-5 whitespace-pre-wrap break-words rounded border border-line bg-white p-5 font-serif text-lg leading-8">
            {(r.segments || []).map((s, i) => (
              <span key={i} title={s.s != null ? pct(s.s) + ' writing-style risk' : undefined}
                className={s.s >= 0.7 ? 'border-b-2 border-bad' : ''}
                style={s.s >= 0.5 ? { background: `rgba(255,225,77,${(0.25 + (s.s - 0.5) * 1.5).toFixed(2)})` } : undefined}>{s.t}</span>
            ))}
          </div>
          {r.fact_checks?.length > 0 && (
            <div className="mt-5">
              <h3 className="font-serif text-xl">Related published fact-checks</h3>
              {r.fact_checks.map((c, i) => (
                <div key={i} className="border-t border-line py-2.5"><b>{c.publisher}:</b> {c.rating}
                  <div className="text-sm text-mut">{c.claim}</div>
                  <a className="font-semibold underline" href={c.url} target="_blank" rel="noopener noreferrer">Read the fact-check</a>
                </div>
              ))}
            </div>
          )}
        </details>
      )}
      <p className="mt-4 text-sm text-mut">This is an automated estimate, not proof. Verify important claims with trusted sources.</p>
    </section>
  )
}
