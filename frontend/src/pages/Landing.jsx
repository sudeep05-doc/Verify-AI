import { Link } from 'react-router-dom'
import { useAuth } from '../auth.jsx'

const btn = 'rounded-md bg-ink px-5 py-2.5 font-semibold text-white'
export default function Landing() {
  const { user } = useAuth()
  return (
    <div>
      <header className="mx-auto flex max-w-5xl items-center justify-between px-6 py-5">
        <Link to="/" className="font-serif text-2xl font-bold">FactChecker.ai</Link>
        <nav className="flex items-center gap-5">
          {user ? <Link to="/dashboard" className={btn}>Dashboard</Link> : <>
            <Link to="/login">Log in</Link><Link to="/signup" className={btn}>Create account</Link></>}
        </nav>
      </header>
      <section className="mx-auto grid max-w-5xl items-center gap-12 px-6 py-12 md:grid-cols-[1.05fr_1fr]">
        <div>
          <h1 className="mb-4 font-serif text-5xl leading-tight font-bold">Paste a claim. See which sentences look fake.</h1>
          <p className="mb-6 max-w-md text-lg text-mut">FactChecker.ai reads a news claim or article, scores every sentence, and shows you where the risk is, instead of just a yes or no.</p>
          <Link to={user ? '/verify' : '/signup'} className={btn}>Start verifying</Link>
        </div>
        <div className="rounded border border-line bg-white p-6 font-serif text-xl leading-8" aria-label="Example output">
          Local officials will meet on Tuesday evening to discuss the new budget.{' '}
          <span className="border-b-2 border-bad" style={{ background: 'rgba(255,225,77,.9)' }}>Leaked documents prove the water supply was secretly poisoned and the government is hiding it.</span>
          <small className="mt-4 block font-sans text-sm text-mut">Example of the annotated result. Highlighted text is what the model finds most suspicious.</small>
        </div>
      </section>
      <section id="how" className="mx-auto grid max-w-5xl gap-8 px-6 py-8 md:grid-cols-3">
        {[['Sentence-level scoring', 'A RoBERTa model rates the whole text and each sentence, so you can see what drives the result.'],
          ['Fact-check lookup', "Your claim is matched against published fact-checks from Google's Fact Check database."],
          ['Your own history', 'Every check is saved to your account so you can reopen or delete it any time.']].map(([t, d]) => (
          <div key={t} className="border-t-2 border-ink pt-3"><h3 className="font-serif text-xl">{t}</h3><p className="text-mut">{d}</p></div>))}
      </section>
      <footer className="mx-auto max-w-5xl px-6 pt-6 pb-12 text-sm text-mut">FactChecker.ai estimates risk using machine learning. It cannot establish truth, so always confirm with trusted sources.</footer>
    </div>
  )
}
