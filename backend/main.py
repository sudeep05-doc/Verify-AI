"""Verify AI API: accounts, text and news-link verification, history, stats."""
import contextvars, hashlib, json, logging, os, re, secrets, shutil, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import envfile  # noqa: F401 - loads backend/.env before the settings below are read
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
import article as articles
import asking
import chat
import detector
import figures
import measures
import numbers_asked
import occasions
import offices
import titles
import mailer
import language
import llm
import ocr
import photos
from auth import check_pw, hash_pw, throttle
from db import Base, SessionLocal, add_missing_columns, engine, get_db
from collections import OrderedDict
from html import escape
from sqlalchemy import delete, update
from models import (AppSetting, Check, CheckEvent, CheckInput, ContactMessage, Feedback, GuestUsage,
                    PasswordReset, SharedResult, User, UserSession)

Base.metadata.create_all(engine)  # add Alembic migrations once the schema stabilises
add_missing_columns()             # new nullable columns on existing tables (e.g. feedback.reviewed)

# Admin switches (admin page, System tab), kept in the database so they survive restarts.
SETTINGS = {"web_search": detector.WEB_SEARCH, "guest_checks": True}


def _apply_settings(values: dict):
    SETTINGS.update(values)
    detector.WEB_SEARCH = SETTINGS["web_search"]


def _load_settings(db: Session):
    stored = {row.key: row.value == "1" for row in db.scalars(select(AppSetting)) if row.key in SETTINGS}
    _apply_settings(stored)
SESSION_SECONDS = 14 * 86400
SECURE_COOKIE = os.getenv("COOKIE_SECURE") == "1"
# Visitors without an account get a few free checks (per browser), with a daily cap per IP address
# so clearing cookies doesn't give unlimited checks; a whole classroom behind one IP still fits.
GUEST_FREE_CHECKS = int(os.getenv("GUEST_FREE_CHECKS", "2"))
GUEST_IP_DAILY = int(os.getenv("GUEST_IP_DAILY", "20"))
GUEST_COOKIE_SECONDS = 365 * 86400
GUEST_LIMIT_MESSAGE = (
    f"You've used your {GUEST_FREE_CHECKS} free checks. "
    "Create a free account or log in to keep verifying."
)
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
app = FastAPI(title="Verify AI")
STARTED = time.time()


MAX_BODY_BYTES = 8 * 1024 * 1024   # a 5 MB image as base64, plus room


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Basic protections for a public site (served over HTTPS through the tunnel)."""
    length = request.headers.get("content-length", "")
    if request.method == "POST" and (not length.isdigit() and "chunked" in request.headers.get("transfer-encoding", "")
                                     or length.isdigit() and int(length) > MAX_BODY_BYTES):
        return JSONResponse({"detail": "That upload is too large. Please use an image under 5 MB."}, status_code=413)
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if SECURE_COOKIE:
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    return response


@app.get("/api/health")
def health():
    """Quick status check for whoever runs the server (no personal data)."""
    local = detector.wikilocal.get()
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - STARTED),
        "models_loaded": detector._nli_clf is not None,
        "image_reading": ocr.available(),
        "photo_library": photos.status()["photos"],
        "wikipedia_local": {"snapshot": local.snapshot, "pages": local.pages} if local else None,
        "web_search": detector.WEB_SEARCH,
        "chat_llm": llm.installed(),
        "judge": llm.can_judge(),
    }


@app.on_event("startup")
def warm_models():
    try:
        with SessionLocal() as db:
            _load_settings(db)
    except Exception:
        logging.exception("Could not load admin settings; using defaults")
    # Load the NLI and style models in the background so the first check is not slow.
    if os.getenv("FACTCHECK_WARMUP", "1") != "0":
        threading.Thread(target=detector.warm_up, daemon=True).start()
        photos.start_updates()     # new fact-check photos, once a day


class SignupIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    email: str = Field(max_length=120)
    password: str = Field(min_length=8, max_length=128)

class LoginIn(BaseModel):
    email: str = Field(max_length=120)
    password: str = Field(max_length=128)

MIN_TEXT = 10           # "Bats are blind.": a short claim is as good as a long one
SHORT_TEXT = 30         # below this, it must hold a claim; words read from an image are often scraps, so they need this much
NO_SHORT_CLAIM = ("Please write a full statement to check, for example \u201cBats are blind.\u201d "
                  "To ask a question, use the Verify page.")


class PhotoInfoIn(BaseModel):
    """What the photo's own hidden data says, read in the browser. Never its location."""
    taken: str | None = Field(default=None, max_length=10, pattern=r"^\d{4}-\d{2}-\d{2}$")
    software: str | None = Field(default=None, max_length=60)


class VerifyIn(BaseModel):
    # Text to check, a link to a news article, or an image (data URL): its text, the caption
    # that came with it, and whether the photo was in a fact-check.
    text: str | None = Field(default=None, max_length=8000)
    url: str | None = Field(default=None, max_length=2000)
    image: str | None = Field(default=None, max_length=7_200_000)   # a 5 MB image, base64-encoded
    chat: bool = False        # sent from the chat page, where short statements are fine
    question: str | None = Field(default=None, max_length=500)   # text is a drafted answer to this question
    caption: str | None = Field(default=None, max_length=2000)
    photo_info: PhotoInfoIn | None = None

class NameIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)

class PasswordIn(BaseModel):
    current: str = Field(max_length=128)
    new: str = Field(min_length=8, max_length=128)

class ConfirmIn(BaseModel):
    password: str = Field(max_length=128)


# Admins: accounts whose email is listed in ADMIN_EMAILS (backend/.env), comma separated.
def _admin_emails():
    return {email.strip().casefold() for email in (os.getenv("ADMIN_EMAILS") or "").split(",") if email.strip()}


def is_admin(u) -> bool:
    return bool(u) and u.email.casefold() in _admin_emails()


def user_out(u): return {"id": u.id, "name": u.name, "email": u.email, "is_admin": is_admin(u)}


def start_session(resp: Response, db: Session, uid: int):
    token = secrets.token_urlsafe(32)
    db.add(UserSession(token_hash=sha(token), user_id=uid, expires=time.time() + SESSION_SECONDS))
    db.commit()
    resp.set_cookie("sid", token, max_age=SESSION_SECONDS, httponly=True, samesite="lax", secure=SECURE_COOKIE)


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    token = request.cookies.get("sid")
    if token:
        s = db.get(UserSession, sha(token))
        if s and s.expires > time.time():
            u = db.get(User, s.user_id)
            if u and not u.disabled:
                return u
    raise HTTPException(401, "Please log in.")


def admin_user(u: User = Depends(current_user)) -> User:
    if not is_admin(u):
        raise HTTPException(403, "This page is for admins only.")
    return u


def optional_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    try:
        return current_user(request, db)
    except HTTPException:
        return None


def _guest_keys(request: Request, response: Response):
    """(browser key, ip-per-day key); gives the browser a guest token on its first visit."""
    token = request.cookies.get("gid")
    if not token:
        token = secrets.token_urlsafe(24)
        response.set_cookie("gid", token, max_age=GUEST_COOKIE_SECONDS, httponly=True,
                            samesite="lax", secure=SECURE_COOKIE)
    ip = request.client.host if request.client else "unknown"
    return sha("guest:" + token), sha(f"ip:{ip}:{time.strftime('%Y-%m-%d', time.gmtime())}")


def _guest_used(db: Session, key: str) -> int:
    row = db.get(GuestUsage, key)
    return row.count if row else 0


def guest_status(request: Request, response: Response, db: Session):
    browser_key, ip_key = _guest_keys(request, response)
    used = _guest_used(db, browser_key)
    blocked = _guest_used(db, ip_key) >= GUEST_IP_DAILY
    remaining = 0 if blocked or not SETTINGS["guest_checks"] else max(0, GUEST_FREE_CHECKS - used)
    return {"limit": GUEST_FREE_CHECKS, "used": min(used, GUEST_FREE_CHECKS), "remaining": remaining,
            "paused": not SETTINGS["guest_checks"]}, (browser_key, ip_key)


def _count_guest_check(db: Session, keys):
    for key in keys:
        row = db.get(GuestUsage, key) or GuestUsage(key=key, count=0)
        row.count += 1
        row.updated = time.time()
        db.add(row)
    db.commit()


ANSWER_TONES = ("real", "fake", "mixed", "unclear")


def answer_of(result: dict):
    """The answer the user saw on the result page, and its tone (real / fake / mixed / unclear).
    Older saved checks have no plain answer, so it is worked out from their overall verdict."""
    plain = result.get("plain") or {}
    if plain.get("answer"):
        tone = plain.get("tone")
        return plain["answer"], tone if tone in ANSWER_TONES else "unclear"
    default = detector._PLAIN_ANSWERS["Not enough evidence"]
    tone, answer, _ = detector._PLAIN_ANSWERS.get(result.get("overall_verdict"), default)
    return answer, tone


def check_out(c: Check):
    text = next((i.content for i in c.inputs if i.kind in ("text", "image")), "")
    if not text:
        # Link checks are listed by the article's headline (or the link itself).
        link = next((i.url for i in c.inputs if i.kind == "url"), "")
        text = (c.result.get("source") or {}).get("title") or link or ""
    answer, tone = answer_of(c.result or {})
    return {"id": c.id, "created": c.created, "input_type": c.input_type, "text": text, **c.result,
            "answer": answer, "answer_tone": tone}


def _headline_signal(headline):
    if not headline or headline["result"] == "unclear":
        return None
    if headline["result"] == "contradicts":
        return {"kind": "headline", "tone": "bad",
                "text": "The headline is not backed up by the article's own text. It may be misleading."}
    return {"kind": "headline", "tone": "good", "text": "The headline matches what the article itself says."}


def analyze_link(url: str):
    """Fetch the article, check its claims (headline first) and add link-specific notes."""
    try:
        page = articles.fetch_article(url)
    except articles.ArticleError as error:
        raise HTTPException(422, str(error)) from error
    if language.uses_other_alphabet(f"{page.title} {page.text}"):
        raise HTTPException(422, f"{language.ENGLISH_ONLY} This article is in another language. "
                                 "Please paste a link to an English report of the same news.")
    headline_text = articles.headline_for_checks(page.title)   # without "LIVE updates"
    title = headline_text
    if title and title[-1] not in ".!?":
        title += "."
    kinds = {signal["kind"] for signal in page.signals}
    if not kinds & {"satire", "fact_checker", "copycat"} and not detector.websearch.is_newsroom(page.domain):
        admitted = articles.admits_satire(page)   # small print on the site's own About page
        if admitted:
            page.signals.insert(0, admitted)
            kinds.add("satire")
    is_satire = "satire" in kinds
    is_fact_check_page = "fact_checker" in kinds
    lead = detector.story_lead(page.title, page.text)
    # The four checks don't depend on each other, so they run at the same time: the
    # slowest one sets the waiting time instead of all four added up.
    with ThreadPoolExecutor(max_workers=4) as pool:
        def start(function, *args, **kwargs):
            return pool.submit(contextvars.copy_context().run, function, *args, **kwargs)

        # The article's own website never counts as evidence for it.
        statements = start(detector.analyze, f"{title}\n\n{page.text}" if title else page.text,
                           exclude_site=page.domain)
        headline_job = start(detector.headline_check, headline_text, page.text)
        cross_job = None if is_satire else start(
            detector.cross_check, headline_text, page.domain, lead, page.text, page.published)
        checks_job = (None if is_satire or is_fact_check_page
                      else start(detector.fact_checker_lookup, headline_text, lead, page.domain,
                                 f"{page.site}\n{page.text}"))
        result, headline = statements.result(), headline_job.result()
        cross = cross_job.result() if cross_job else {"searched": False, "reporting": [], "disputing": []}
        fact_checks = checks_job.result() if checks_job else []
    if not is_satire:
        _add_headline_support(result, cross, page, headline_text, lead)
    result["fact_checks"] = fact_checks
    source = page.to_dict()
    source["headline"] = headline
    source["cross_check"] = cross
    signals = [signal for signal in (
        _fact_check_signal(fact_checks), _headline_signal(headline), _cross_check_signal(cross, page),
    ) if signal]
    source["signals"] = [*signals, *source["signals"]]
    result["source"] = source
    _link_answer(result, page, headline, cross)
    _apply_fact_checks(result, fact_checks, len(cross.get("reporting", [])))
    return page, result


def _add_headline_support(result, cross, page, headline=None, lead=""):
    """Outlets whose headline confirmed the article's own headline while its statements were
    checked are outlets reporting the story too (the two checks must not disagree), when their
    headline names a place or person of the story, as the cross-check requires."""
    headline = page.title if headline is None else headline
    title = (headline or "").strip().rstrip(".").casefold()
    if not detector._same_time(getattr(page, "published", ""), time.strftime("%Y-%m-%d")):
        return   # an old article: today's headlines are about something newer
    names = detector.story_names(headline, lead, getattr(page, "text", "") or "")
    if not title:
        return

    def from_headline(claim):   # the whole headline, or one part of a two-part headline
        text = claim["claim"].strip().rstrip(".").casefold()
        return len(text) >= 15 and (title.startswith(text) or text.startswith(title[:40]) or text in title)

    known = {outlet["name"].casefold() for outlet in cross["reporting"] + cross["disputing"]}
    headline_claims = [claim for claim in result.get("claims") or [] if from_headline(claim)]
    for item in (item for claim in headline_claims for item in claim.get("evidence", [])):
        name = item["source"].partition(": ")[2]
        if (item["source"].startswith("News:") and item.get("stance") == "SUPPORTS"
                and not re.search(r"\bfact[\s-]?check", f"{name} {item['snippet']}", re.I)
                and name and name.casefold() not in known and detector.shares_story_name(names, item["snippet"])):
            cross["reporting"].append({"name": name, "title": item["snippet"], "url": item["url"], "published": ""})
            known.add(name.casefold())
            cross["searched"] = True


def analyze_text(text: str, given=None):
    """Check pasted text, and ask fact-checkers whether its main claim has been checked already
    (most viral fakes, e.g. WhatsApp forwards, are debunked within hours)."""
    result = detector.analyze(text, given=given) if given else detector.analyze(text)
    segments = [segment.strip() for segment in detector._segments(text) if len(segment.strip()) >= 25]
    fact_checks = detector.fact_checker_lookup(segments[0], segments[1] if len(segments) > 1 else "") if segments else []
    result["fact_checks"] = fact_checks
    _apply_fact_checks(result, fact_checks, 0)
    return result


def _fact_check_names(items):
    names = list(dict.fromkeys(item["name"].replace(" Fact Check", "") for item in items))
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _fact_check_signal(fact_checks):
    false = [item for item in fact_checks if item["verdict"] == "false"]
    true = [item for item in fact_checks if item["verdict"] == "true"]
    if false:
        return {"kind": "fact_check_lookup", "tone": "bad",
                "text": f"Debunked by {_fact_check_names(false)}: \u201c{false[0]['title']}\u201d"}
    if true:
        return {"kind": "fact_check_lookup", "tone": "good",
                "text": f"Checked and found true by {_fact_check_names(true)}."}
    if fact_checks:
        return {"kind": "fact_check_lookup", "tone": "warn",
                "text": f"Fact-checkers have looked at this claim ({_fact_check_names(fact_checks)}). Read their verdict."}
    return None


def _apply_fact_checks(result, fact_checks, reporting):
    """A fact-checker's debunk of the same claim decides the answer: "Likely FAKE"
    (or "Disputed" when several trusted outlets also report the story as true)."""
    plain = result.get("plain")
    if plain is None or "overall_verdict" not in result or plain.get("answer", "").startswith(("SATIRE", "Trusted")):
        return
    false = [item for item in fact_checks if item["verdict"] == "false"]
    true = [item for item in fact_checks if item["verdict"] == "true"]
    labels = [claim.get("label") for claim in result.get("claims", [])]
    if false and labels and all(label == "SUPPORTS" for label in labels):
        # Our own sources confirm every statement: the debunk is probably about a similar but
        # different claim. It stays listed under "Fact-checkers on this claim".
        return
    if false and reporting >= 2:
        result["overall_verdict"] = "Mixed"
        plain.update(tone="mixed", answer="Disputed",
                     summary=f"Trusted outlets report this story, but {_fact_check_names(false)} found the claim "
                             f"false: \u201c{false[0]['title']}\u201d. Read the fact-check before sharing.")
    elif false:
        result["overall_verdict"] = "Mostly refuted"
        plain.update(tone="fake", answer="Likely FAKE",
                     summary=f"Fact-checkers have debunked this. {_fact_check_names(false)}: "
                             f"\u201c{false[0]['title']}\u201d")
    elif true and result["overall_verdict"] == "Not enough evidence":
        result["overall_verdict"] = "Mostly supported"
        plain.update(tone="real", answer="Likely REAL",
                     summary=f"{_fact_check_names(true)} checked this claim and found it true.")


def _outlet_names(outlets, limit=3):
    names = [outlet["name"] for outlet in outlets[:limit]]
    more = len(outlets) - len(names)
    text = ", ".join(names[:-1]) + (f" and {names[-1]}" if len(names) > 1 else names[0] if names else "")
    return text + (f" and {more} more" if more > 0 else "")


def _cross_check_signal(cross, page):
    """What other trusted outlets say about the same story."""
    if not cross.get("searched"):
        return None
    reporting, disputing = cross["reporting"], cross["disputing"]
    fact_check = any(signal["kind"] == "fact_checker" for signal in (page.signals if page else []))
    if disputing and not reporting and not fact_check:
        return {"kind": "cross_check", "tone": "bad",
                "text": f"Other trusted outlets report this differently: {_outlet_names(disputing)}."}
    if reporting:
        count = len(reporting)
        differ = (f" Some report details differently: {_outlet_names(disputing)}." if disputing else "")
        return {"kind": "cross_check", "tone": "warn" if disputing else "good",
                "text": f"Also reported by {count} other trusted news outlet{'s' if count > 1 else ''}: "
                        f"{_outlet_names(reporting)}.{differ}"}
    if fact_check:
        return None  # a fact-check debunks a rumour; other outlets rarely repeat its wording
    return {"kind": "cross_check", "tone": "warn",
            "text": "We couldn't find this story on any other trusted news outlet yet. "
                    "Wait for other outlets to confirm it before sharing."}


_FACT_CHECK_FALSE = detector.FACT_CHECK_FALSE   # shared with the fact-checker lookup
_FACT_CHECK_TRUE = detector.FACT_CHECK_TRUE


def _link_answer(result, page, headline, cross):
    """Satire sites, fact-check articles and stories confirmed by other outlets get their own answer."""
    kinds = {signal["kind"] for signal in page.signals}
    plain = result.get("plain")
    if plain is None or "overall_verdict" not in result:
        return
    site = page.site or page.domain
    copycat = next((signal for signal in page.signals if signal["kind"] == "copycat"), None)
    if copycat:
        result["overall_verdict"] = "Mostly refuted"
        plain.update(tone="fake", answer="Likely FAKE: copycat website",
                     summary=f"{page.domain} copies the look of {copycat['original']} but is not that website. "
                             f"Look for the story on {copycat['original']} itself, and don't share this link.")
        return
    if "satire" in kinds:
        result["overall_verdict"] = "Mostly refuted"
        plain.update(tone="fake", answer="SATIRE: not real news",
                     summary=f"{site} is a satire website. Its stories are made up, so don't share them as news.")
        return
    if "fact_checker" in kinds:
        title = page.title or ""
        if _FACT_CHECK_FALSE.search(title):
            finding = "the viral claim it examines is false or misleading"
        elif _FACT_CHECK_TRUE.search(title):
            finding = "the claim it examines is true"
        else:
            finding = "read its verdict in the article"
        result["overall_verdict"] = "Mostly supported"
        plain.update(tone="real", answer="Trusted FACT-CHECK",
                     summary=f"This is a fact-check by {site}, an independent fact-checking website. "
                             f"Its finding: {finding}.")
        return
    reporting = cross.get("reporting", [])
    refuted = sum(1 for claim in result.get("claims", []) if claim.get("label") == "REFUTES")
    # One other outlet is enough when the article itself is from a trusted outlet, its headline
    # matches its text and nothing in it is contradicted (two trusted outlets in all).
    one_is_enough = (
        len(reporting) == 1 and detector.websearch.is_trusted(page.domain) and headline.get("result") == "matches"
        and refuted == 0 and not cross.get("disputing")
    )
    if (
        (len(reporting) >= 2 or one_is_enough)
        # Three or more outlets outweigh our reading of whether the headline fits its own text.
        and (headline.get("result") != "contradicts" or len(reporting) >= 3)
        and len(reporting) > len(cross.get("disputing", []))
        and (result["overall_verdict"] == "Not enough evidence" or refuted <= 1)
    ):
        # Other outlets confirm the story. One sentence that conflicts with a source (often a
        # sentence about the past, read out of context) does not make the whole story fake.
        result["overall_verdict"] = "Mostly supported"
        note = (" One statement in the article conflicts with a source; see \u201cWhy?\u201d below."
                if refuted else "")
        if cross.get("disputing"):
            note += (f" Some details differ between outlets ({_outlet_names(cross['disputing'])}): "
                     "compare them before sharing.")
        figures = [outlet for outlet in reporting if outlet.get("figures_differ")]
        if figures:
            note += f" {_outlet_names(figures)} report{'s' if len(figures) == 1 else ''} different figures."
        plain.update(tone="real", answer="Likely REAL",
                     summary=(f"{len(reporting)} other trusted news outlets report the same story "
                              if len(reporting) > 1 else "Another trusted news outlet reports the same story ")
                             + f"({_outlet_names(reporting)}).{note}")
    elif result["overall_verdict"] == "Not enough evidence" and cross.get("searched") and not reporting:
        plain["summary"] = "No other trusted news outlet has reported this story yet, so we can't confirm it."


@app.post("/api/signup")
def signup(body: SignupIn, request: Request, resp: Response, db: Session = Depends(get_db)):
    throttle("signup:" + request.client.host, 10, 3600)
    email = body.email.strip().lower()
    if not EMAIL.match(email):
        raise HTTPException(422, "Enter a valid email address.")
    u = User(name=body.name.strip(), email=email, pw_hash=hash_pw(body.password))
    db.add(u)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "An account with this email already exists.")
    start_session(resp, db, u.id)
    return user_out(u)


@app.post("/api/login")
def login(body: LoginIn, request: Request, resp: Response, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    throttle(f"login:{request.client.host}:{email}", 8, 600)
    u = db.scalar(select(User).where(User.email == email))
    if not u or not check_pw(body.password, u.pw_hash):
        raise HTTPException(401, "Invalid email or password.")
    if u.disabled:
        raise HTTPException(403, "This account has been disabled. Use the contact page if you think this is a mistake.")
    start_session(resp, db, u.id)
    return user_out(u)


@app.post("/api/logout")
def logout(request: Request, resp: Response, db: Session = Depends(get_db)):
    token = request.cookies.get("sid")
    if token and (s := db.get(UserSession, sha(token))):
        db.delete(s); db.commit()
    resp.delete_cookie("sid")
    return {"ok": True}


@app.get("/api/me")
def me(u: User = Depends(current_user)): return user_out(u)


@app.patch("/api/me")
def rename(body: NameIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    u.name = body.name.strip(); db.commit()
    return user_out(u)


@app.post("/api/me/password")
def change_password(body: PasswordIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    throttle(f"pw:{u.id}", 5, 600)
    if not check_pw(body.current, u.pw_hash):
        raise HTTPException(403, "Current password is incorrect.")
    u.pw_hash = hash_pw(body.new); db.commit()
    return {"ok": True}


@app.post("/api/me/delete")
def delete_account(body: ConfirmIn, resp: Response, u: User = Depends(current_user), db: Session = Depends(get_db)):
    throttle(f"del:{u.id}", 5, 600)
    if not check_pw(body.password, u.pw_hash):
        raise HTTPException(403, "Password is incorrect.")
    _delete_user(db, u)
    resp.delete_cookie("sid")
    return {"ok": True}


@app.get("/api/guest")
def guest(request: Request, response: Response, db: Session = Depends(get_db)):
    """How many free checks a visitor without an account has left."""
    return guest_status(request, response, db)[0]


@app.post("/api/verify")
def verify(body: VerifyIn, u: User | None = Depends(optional_user), db: Session = Depends(get_db),
           request: Request = None, response: Response = None):
    try:
        url = (body.url or "").strip()
        text = (body.text or "").strip()
        image = body.image or ""
        question = (body.question or "").strip()
        if not url and not image and len(text) < MIN_TEXT:
            raise HTTPException(422, f"Please enter at least {MIN_TEXT} characters, or a news link.")
        # Before the free-check count and the request limit: this uses up nothing.
        if not url and not image and language.uses_other_alphabet(text):
            raise HTTPException(422, f"{language.ENGLISH_ONLY} Please paste the English version of this news.")
        # "Hello there": nothing to check, so no free check is used either. The chat has read the message already.
        if not url and not image and not body.chat and len(text) < SHORT_TEXT and not detector.extract_claims(text):
            raise HTTPException(422, NO_SHORT_CLAIM)
        if image and language.uses_other_alphabet(body.caption):
            raise HTTPException(422, f"{language.ENGLISH_ONLY} Please write the caption in English, "
                                     "or leave it empty to look for the photo only.")
        if u is None:
            return verify_as_guest(url, text, request, response, db, image, body.caption, body.photo_info, question)
        throttle(f"verify:{u.id}", 6, 60)
        # Sync endpoint: runs in a worker thread.
        started = time.perf_counter()
        kind, content, result, extra = _analyze(url, text, image, body.caption, body.photo_info, question)
        return check_out(_save_check(db, u, kind, content, result, extra, started))
    except HTTPException:
        raise
    except Exception as error:
        logging.exception("Unexpected error while verifying text")
        _log_event(db, kind="url" if body.url else "image" if body.image else "text", guest=u is None,
                   user_id=u.id if u else None, ok=False)
        try:
            db.rollback()
        except Exception:
            logging.exception("Failed to roll back the verification transaction")
        raise HTTPException(
            status_code=503,
            detail="Verification is temporarily unavailable. Please try again later.",
        ) from error


_check_log = logging.getLogger("verifyai.checks")
if not _check_log.handlers:   # one line per check in logs/server.log, even though the root logger is quiet
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    _check_log.addHandler(_handler)
    _check_log.setLevel(logging.INFO)
    _check_log.propagate = False


def _save_check(db: Session, u: User, kind: str, content: str, result: dict, extra, started: float) -> Check:
    """Store a signed-in user's check. Images keep only the text read from them, never the image."""
    if kind == "url":
        inputs = [CheckInput(kind="url", url=extra, content=content)]
    elif kind == "image":
        inputs = [CheckInput(kind="image", content=content, mime=extra)]
    else:
        inputs = [CheckInput(kind="text", content=content)]
    _record_timing(db, result, kind, started, guest=False, user_id=u.id)
    c = Check(user_id=u.id, input_type=kind, verdict=result["verdict"], probability=result["probability"],
              result=result, inputs=inputs)
    db.add(c); db.commit()
    return c


def _record_timing(db: Session, result: dict, kind: str, started: float, guest: bool, user_id: int | None = None):
    """Save how long the check took with its result, log one line, and count it for the admin overview."""
    seconds = round(time.perf_counter() - started, 2)
    result["timing"] = {"seconds": seconds}
    answer, tone = answer_of(result)
    claims = len(result.get("claims") or [])
    _check_log.info("check kind=%s guest=%s seconds=%.2f answer=%s claims=%d", kind, guest, seconds, answer, claims)
    _log_event(db, kind=kind, guest=guest, user_id=user_id, ok=True, seconds=seconds, tone=tone, claims=claims)


def _log_event(db: Session, **fields):
    """One anonymous row per check (no text) for the admin overview; never fails a check."""
    try:
        db.add(CheckEvent(**fields)); db.commit()
    except Exception:
        logging.exception("Could not record a check event")
        db.rollback()


def _analyze(url: str, text: str, image: str = "", caption: str | None = None, info: PhotoInfoIn | None = None,
             question: str = ""):
    """(kind, text checked, result, extra): extra is the article's final link or the image type."""
    if url:
        page, result = analyze_link(url)
        return "url", page.text, result, page.final_url
    if image:
        return analyze_image(image, caption or "", info)
    if question:
        with detector.without_judge():
            return "text", question, answer_question(question, text), None
    return "text", text, analyze_text(text), None


def _passages_for(question: str, found: list, drafted: str) -> list:
    """[(source, text)] that may answer the question: what a search for it finds, then what the first check found."""
    try:
        searched = detector.question_passages(question, drafted)
    except Exception:  # noqa: BLE001 - the first check's evidence is still there
        logging.getLogger("verifyai").exception("Searching for a question failed")
        searched = []
    first = [(item["source"], item["snippet"]) for item in found if item.get("snippet")]
    facts = [item for item in first if item[0].startswith("Wikidata:")]
    return list({text: (source, text) for source, text in facts + searched + first}.values())


def _confirms(result: dict, question: str, answer: str) -> bool:
    """Is the answer true, and is every number in it given by the evidence shown? The evidence model may find
    "450 people per square kilometre" likely from a total alone, which proves nothing."""
    if not result or answer_of(result)[1] != "real":
        return False
    shown = [question] + [item.get("title") or "" for item in result.get("fact_checks") or []]
    for claim in result.get("claims") or []:
        shown.append((claim.get("explanation") or {}).get("why") or "")
        shown += [item.get("snippet") or "" for item in claim.get("evidence") or [] if item.get("stance") == "SUPPORTS"]
    if not asking.whole_capital(question, shown[1:]) or not asking.same_place(question, answer, shown[1:]):      # "Raman won the Nobel Prize" says nothing of "the first Indian to win"
        return False
    return not figures.unstated(answer, "\n".join(shown)) and not titles.limited(answer, "\n".join(shown[1:]))


def _number_answer(question: str, drafted: str) -> dict | None:
    """The answer to "How many bones are in the human body?", read from the sentences that give that number."""
    try:
        asked, found = detector.number_sentences(question, drafted if drafted != question else "")
    except Exception:  # noqa: BLE001 - the ordinary search still follows
        logging.getLogger("verifyai").exception("Looking for a number failed")
        return None
    if not found:
        return None
    text = "\n".join(sentence for _, _, sentence, _ in found)
    answer = drafted if drafted != question and not figures.unstated(drafted, text) else ""
    if not answer or not numbers_asked.says(asked, answer, found):      # "11,034 feet" is not the "11,034 m" of the source
        answer = chat.read_answer(question, [(f"Wikipedia: {page[0]}", sentence) for _, page, sentence, _ in found])
    if not answer or numbers_asked.says(asked, answer, found) is False:
        return None
    result = analyze_text(answer, given=(asked, tuple(found)))
    if not _confirms(result, question, answer):
        return None
    result.update(question=question, reply=answer)
    return result


def _evidence_answer(question: str) -> dict | None:
    """The answer as Wikipedia's own sentences give it, found by the question's words alone."""
    try:
        found = detector.answering_sentences(question)
    except Exception:  # noqa: BLE001 - the ordinary search still follows
        logging.getLogger("verifyai").exception("Looking for a question's sentences failed")
        return None
    read = lambda: chat.read_answer(question, [(f"Wikipedia: {page[0]}", sentence) for _, page, sentence, _ in found], most=len(found)) if found else ""
    answer = read()
    if answer and asking.kind(question) == "person" and not asking.names_somebody(answer, question):
        # "No one person discovered oxygen" is no answer to "who": read on without that sentence.
        said = detector._claim_words(answer)
        found = [one for one in found if len(said - detector._claim_words(one[2])) > 0.2 * len(said)]
        answer = read()
        answer = answer if asking.names_somebody(answer, question) else ""
    if not answer:
        return None
    # The sentences that hold the answer's own words are its proof.
    new = detector._claim_words(answer) - detector._claim_words(question)
    proof = sorted(found, key=lambda one: -len(new & detector._claim_words(f"{one[1][0]} {one[2]}")))
    result = analyze_text(answer, given=(None, tuple(proof)))
    shown = [item["snippet"] for claim in result.get("claims") or [] for item in claim.get("evidence") or [] if item.get("stance") == "SUPPORTS"]
    if not _confirms(result, question, answer) or _outdated(question, answer) or not asking.speaks_of(question, shown):
        return None
    result.update(question=question, reply=answer)
    return result


def _remembered_answer(question: str, guess: str) -> dict | None:
    """What the language model remembers, only if a trusted source says the same. The source is the answer's proof."""
    if not guess or guess == question:
        return None
    result = analyze_text(guess)
    if _confirms(result, question, guess) and not _outdated(question, guess):
        result.update(question=question, reply=guess)
        return result
    return _said_elsewhere(question, guess)


def _said_elsewhere(question: str, drafted: str) -> dict | None:
    """The drafted answer, checked with the sentences of Wikipedia that hold both the question's words and the answer."""
    try:
        found = detector.answer_sentences(question, drafted)
    except Exception:  # noqa: BLE001 - the question itself is still searched for
        logging.getLogger("verifyai").exception("Looking for an answer's sentence failed")
        return None
    result = analyze_text(drafted, given=(None, tuple(found))) if found else {}
    if not _confirms(result, question, drafted):
        return None
    result.update(question=question, reply=drafted)
    return result


def _outdated(question: str, answer: str) -> bool:
    """Do the clearest sentences give another number? The language model remembers 79 moons of Jupiter, and an old
    sentence in the article ("in July 2018 ... 79") seems to confirm it, but today it has more."""
    try:
        asked, found = detector.number_sentences(question, every=True)
    except Exception:  # noqa: BLE001 - the check before this one stands
        logging.getLogger("verifyai").exception("Comparing a number failed")
        return False
    return bool(asked) and numbers_asked.contradicted(asked, found, answer)


def answer_question(question: str, drafted: str) -> dict:
    """The answer to a question, in the unit it asks for ("How tall is the Eiffel Tower in feet?")."""
    wanted = measures.unit_asked(question)
    result = _size_answer(question) or _holder_answer(question) or _who_answer(question) or _own_article_answer(question)
    result = result or _answer_question(measures.without_unit(question), drafted)
    if result.get("reply") and (office := offices.asked(question)) and not _says_it_now(result, office):
        result = _no_answer(question, result, "We found reports about this, but none that shows who holds the position now. "
                                              "An old report could name somebody who has left, so we'd rather not guess.")
    result["question"] = question
    if result.get("reply") and not result.get("said"):
        remark, apart = detector.size_remark(question, result["reply"])
        if apart > 1.25:       # the size of one wall, or of a copy: no answer to "how tall is Angkor Wat?"
            result = _no_answer(question, result, "Our sources give very different sizes for this, perhaps of different parts of it. "
                                                  "We can't tell which one answers your question, so we'd rather not guess.")
        elif remark:
            result["note"] = remark
    if result.get("reply") and wanted and (said := measures.converted(result["reply"], wanted)):
        result["reply"], result["note"] = said[0], " ".join(filter(None, (said[1], result.get("note"))))
    return result


def _says_it_now(result: dict, office) -> bool:
    """Is the holder of an office proved by the person's own article or by Wikidata's record, and not by a report of any age?"""
    words = lambda text: {word.casefold() for word in re.findall(r"[^\W\d_]{3,}", text or "")}
    who = words(result.get("reply")) - words(offices.title_of(office)) - words(office.pattern)
    for claim in result.get("claims") or []:
        for item in claim.get("evidence") or []:
            source, snippet = item["source"], item.get("snippet") or ""
            if item.get("stance") != "SUPPORTS" or not who & words(snippet):
                continue
            if source.startswith("Wikidata:"):
                return True
            # its own article: "Sheikh Hasina", not "Prime Minister of Bangladesh" or "Mindy Grossman"
            if source.startswith("Wikipedia: ") and who & words(source[11:]) and offices.holds(detector._split_evidence_sentences(snippet), office)[0]:
                return True
    return False


def _holder_answer(question: str) -> dict | None:
    """Who holds an office now, as that person's own article says it. Old reports and the language model remember others."""
    try:
        office = offices.asked(question)
        found = detector.holder_of(office) if office else None
    except Exception:  # noqa: BLE001 - the ordinary search still follows
        logging.getLogger("verifyai").exception("Looking up an office failed")
        return None
    if not found:
        return None
    page, sentence = found
    answer = f"{re.sub(r' [(].*[)]$', '', page[0])} is {offices.title_of(office)}."
    result = analyze_text(answer, given=(None, ((3.0, page, sentence, None),)))
    if not _confirms(result, question, answer):
        return None
    result.update(question=question, reply=answer)
    return result


def _who_answer(question: str) -> dict | None:
    """Who somebody is, as their own article introduces them. The language model's memory mixes up relatives."""
    try:
        found = detector.who_is(question)
    except Exception:  # noqa: BLE001 - the ordinary search still follows
        logging.getLogger("verifyai").exception("Looking up a person failed")
        return None
    if found == ():
        return _no_answer(question, {})
    if not found:
        return None
    answer, page, more = found
    result = analyze_text(answer)
    if not _confirms(result, question, answer):
        return None
    result.update(question=question, reply=answer, said=f"This is how Wikipedia's own article, {page[0]}, introduces them."
                  + (f" It goes on: \u201c{more}\u201d" if more else ""))
    return result


def _own_article_answer(question: str) -> dict | None:
    """When something was launched, opened or founded, and who wrote a book, as the right article says it. The language
    model remembers the year the Titanic sank, and the director who filmed the book."""
    try:
        found = detector.who_wrote(question) or detector.when_it_happened(question)
    except Exception:  # noqa: BLE001 - the ordinary search still follows
        logging.getLogger("verifyai").exception("Reading the thing's own article failed")
        return None
    if not found or not found[0]:
        return None
    answer, given = found[:2]
    result = analyze_text(answer, given=(None, tuple(given)))
    if not _confirms(result, question, answer):
        return None
    result.update(question=question, reply=answer)
    return result


def _not_denied(question: str, drafted: str) -> str:
    """The remembered answer, or the bare question when the thing's own article dates this to other years only."""
    try:
        found = detector.when_it_happened(question)
    except Exception:  # noqa: BLE001
        return drafted
    said = set(occasions.YEAR.findall(drafted))
    return question if found and said and not said & found[2] else drafted


def _size_answer(question: str) -> dict | None:
    """How tall, long or deep something is, as its own article says it."""
    try:
        found = detector.size_of(question)
    except Exception:  # noqa: BLE001 - the ordinary search still follows
        logging.getLogger("verifyai").exception("Looking for a size failed")
        return None
    if not found:
        return None
    answer, page, sentence, metres = found
    result = analyze_text(answer, given=(numbers_asked.parse(question), ((9.0, page, sentence, metres),)))
    if not _confirms(result, question, answer):
        return None
    # Wikidata alone gives Tokyo Tower 399.6 metres; its article says 333.
    if page[0].startswith("Wikidata: ") and any(item.get("stance") == "REFUTES" for claim in result["claims"] for item in claim["evidence"]):
        return None
    where = f"{page[0]}, the public record behind Wikipedia" if page[0].startswith("Wikidata: ") else f"Wikipedia's own article, {page[0]}"
    result.update(question=question, reply=answer, said=f"This is the size given by {where}.")
    return result


def _answer_question(question: str, drafted: str) -> dict:
    """An answer a trusted source gives. What the language model remembers is right only about six times in ten, so it counts
    only when a source says the same; otherwise the answer is read in the sentences the question's own words find."""
    question = chat.without_opening(question)
    if figures.asked(drafted):      # "how many people live there?" with its country filled in: no answer yet
        question = drafted
    known = detector.figure_reply(question, drafted)
    if not known:
        if answered := _number_answer(question, drafted):
            return answered
        guess = _not_denied(question, chat.remembered(question) if drafted == question else drafted)
        if answered := _remembered_answer(question, guess) or _evidence_answer(question):
            return answered
        drafted = guess or question
    remembered = "" if known or drafted == question else drafted
    drafted = known or drafted
    result = analyze_text(drafted) if drafted != question else {}
    if not known:
        # What was found while checking the guess is read like any other evidence; the guess itself is not an answer.
        found = [item for claim in result.get("claims") or [] for item in claim.get("evidence") or []]
        about = ", ".join(detector._entity_mentions(remembered)[:2]) if remembered else ""
        drafted = chat.read_answer(question, _passages_for(question, found, remembered), about)
        result = (result if drafted == remembered else analyze_text(drafted)) if drafted else result
        if drafted and _confirms(result, question, drafted) and _outdated(question, drafted):
            return _no_answer(question, result)
    if drafted and _confirms(result, question, drafted):
        result.update(question=question, reply=drafted)
        year, given = figures.year_asked(question), figures.claimed(drafted) if known else None
        if year and given and given.year and given.year < year:
            result["note"] = f"We found no trusted figure for {year} yet. This is the newest one, from {given.year}."
        return result
    return _no_answer(question, result)


def _no_answer(question: str, result: dict, why: str = "") -> dict:
    """No confirmed answer, and the reason. The guess itself is never shown."""
    found = [item for claim in result.get("claims") or [] for item in claim.get("evidence") or [] if item.get("snippet")]
    told = {}
    try:
        told = detector.why_unproven("", found, question)
    except Exception:  # noqa: BLE001 - the plain sentence below still says what happened
        logging.getLogger("verifyai").exception("Could not say why a question stayed open")
    closest = {key: told[key] for key in ("source", "url", "quote")} if told.get("quote") else None
    return {"verdict": "Uncertain", "probability": 0.0, "claims": [], "overall_verdict": "Not enough evidence",
            "verdict_summary": "No confirmed answer", "fact_checks": [], "question": question, "closest": closest,
            "plain": {"tone": "unclear", "answer": "Can't tell", "breakdown": "",
                      "summary": why or told.get("why") or "We couldn't confirm an answer to this question from trusted sources."}}


IMAGE_NOTE = ("We checked the words, and whether the photo is in our library of fact-checked photos. "
              "We can't yet tell whether the picture itself is real, edited or AI-made.")
NO_WORDS = ("We couldn't find enough readable English text in this image. Add what the post says in the box "
            "below the image, and we'll check that.")


def analyze_image(image: str, caption: str, info: PhotoInfoIn | None = None):
    """Check a post: the caption typed by the user, the words in the image, and the photo itself."""
    try:
        data, mime = ocr.decode(image)
    except ocr.ImageError as error:
        raise HTTPException(422, str(error)) from error
    caption = re.sub(r"[ \t]+", " ", caption).strip()
    with ThreadPoolExecutor(max_workers=2) as pool:      # reading and photo search at the same time
        reading, looking = pool.submit(_image_text, data, bool(caption)), pool.submit(_photo_search, data)
        found, matches = reading.result(), looking.result()
    words = ocr.join_caption(caption, found)
    if len(words) >= SHORT_TEXT:
        result = analyze_text(words)
    elif matches:
        result = _photo_only_result()    # nothing to check but the photo is known: still worth showing
    else:
        raise HTTPException(422, NO_WORDS if not caption else
                            f"Please write at least {SHORT_TEXT} characters about what the post says.")
    result["source"] = {"type": "image", "text": found, "caption": caption, "note": IMAGE_NOTE,
                        "info": info.model_dump(exclude_none=True) if info else {}}
    _apply_photo(result, words, matches)
    return "image", words or f"Photo from: {matches[0]['title']}", result, mime


def _image_text(data: bytes, optional: bool) -> str:
    """The English words in the image. With a caption to check, failing to read the image isn't an error."""
    try:
        found = ocr.clean(ocr.read_text(data))
        # Other languages come out as nonsense, which must not be checked as if someone wrote it.
        return found if language.reads_as_english(found) else ""
    except ocr.ImageError as error:
        if optional:
            return ""
        raise HTTPException(422, str(error)) from error
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        logging.warning("Image reading failed: %s", error)
        if optional:
            return ""
        raise HTTPException(503, "We couldn't read images right now. Please paste the text instead.") from error


def _photo_search(data: bytes):
    """Fact-checks showing this photo, or None when we couldn't look. Never fails the check."""
    try:
        return photos.search(data)
    except Exception:
        logging.exception("The photo search failed")
        return None


def _photo_only_result():
    return {"verdict": "Uncertain", "probability": 0.0, "claims": [], "overall_verdict": "Not enough evidence",
            "verdict_summary": "No factual claims found", "fact_checks": [],
            "plain": {"tone": "unclear", "answer": "Can't tell", "breakdown": "",
                      "summary": "There were no words to check, but this photo is in a fact-check. "
                                 "Add what the post says to get an answer."}}


def _apply_photo(result, words, matches):
    """Add the fact-checks that show this photo. Only one about the same story may change the
    answer: the same photo can be used in many posts, and some of them are true."""
    found = []
    for match in matches or []:
        same_story, verdict = detector.same_photo_story(words, match["title"])
        found.append({key: match[key] for key in ("name", "url", "published", "sure", "mirrored")} | {
            "title": detector._without_site_suffix(match["title"]), "verdict": verdict, "same_story": same_story})
    library = photos.status()
    result["source"]["photo"] = {"searched": matches is not None, "matches": found,
                                 "library": {"photos": library["photos"], "articles": library["articles"]}}
    about_this = [m for m in found if m["same_story"] and m["sure"]]
    known = {item.get("url") for item in result.get("fact_checks") or []}
    new = [{key: m[key] for key in ("name", "title", "url", "published", "verdict")}
           for m in about_this if m["url"] not in known]
    if new:
        result["fact_checks"] = [*new, *(result.get("fact_checks") or [])]
    false = [m for m in about_this if m["verdict"] == "false"]
    labels = [claim.get("label") for claim in result.get("claims", [])]
    if false and result.get("plain"):
        # The event may well be real and only the photo wrong: then the post is partly false.
        found_by = f"{_fact_check_names(false[:1])}: \u201c{false[0]['title']}\u201d"
        if labels and all(label == "SUPPORTS" for label in labels):
            result["overall_verdict"] = "Mixed"
            result["plain"].update(tone="mixed", answer="Partly FALSE",
                                   summary="The words match trusted sources, but fact-checkers have debunked "
                                           f"this photo with this story. {found_by}")
        else:
            result["overall_verdict"] = "Mostly refuted"
            result["plain"].update(tone="fake", answer="Likely FAKE",
                                   summary=f"Fact-checkers have already debunked this photo with this story. {found_by}")
    elif new:
        _apply_fact_checks(result, new, 0)
    elsewhere = [m for m in found if m["sure"] and not m["same_story"]]
    plain = result.get("plain") or {}
    if elsewhere and result.get("claims") and plain.get("tone") == "real":
        plain["summary"] += (f" But be careful with the photo: it also appears in a fact-check by "
                             f"{_fact_check_names(elsewhere[:1])}.")


def verify_as_guest(url: str, text: str, request: Request, response: Response, db: Session, image: str = "",
                    caption: str | None = None, info: PhotoInfoIn | None = None, question: str = ""):
    """Free checks without an account: not saved to any history, limited per browser and IP."""
    status, keys = guest_status(request, response, db)
    if status["remaining"] <= 0:
        raise HTTPException(403, GUEST_LIMIT_MESSAGE)
    ip = request.client.host if request.client else "unknown"
    throttle(f"verify:guest:{ip}", 6, 60)
    started = time.perf_counter()
    kind, content, result, _ = _analyze(url, text, image, caption, info, question)
    _record_timing(db, result, kind, started, guest=True)
    # Only successful checks count, so a broken link doesn't use up a free check.
    _count_guest_check(db, keys)
    left = status["remaining"] - 1
    shown = content if kind in ("text", "image") else (result.get("source") or {}).get("title") or url
    answer, tone = answer_of(result)
    out = {"id": None, "created": time.time(), "input_type": kind, "text": shown, **result,
           "answer": answer, "answer_tone": tone}
    return {**out, "result_key": _remember_guest_result(out),
            "guest": {"limit": GUEST_FREE_CHECKS, "used": GUEST_FREE_CHECKS - left, "remaining": left}}


# Guest results are not saved, but a guest may rate or share one right after seeing it. The
# server keeps its own copy for a while, so a shared page can never show a result the browser
# made up.
GUEST_RESULT_SECONDS = 3 * 3600
_guest_results: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_guest_results_lock = threading.Lock()


def _remember_guest_result(out: dict) -> str:
    key = secrets.token_urlsafe(18)
    with _guest_results_lock:
        _guest_results[key] = (time.time(), out)
        while len(_guest_results) > 2000:
            _guest_results.popitem(last=False)
    return key


def _guest_result(key: str | None) -> dict | None:
    if not key:
        return None
    with _guest_results_lock:
        found = _guest_results.get(key)
    if not found or found[0] < time.time() - GUEST_RESULT_SECONDS:
        return None
    return found[1]


def _owned_result(db: Session, u: User | None, check_id: int | None, result_key: str | None):
    """The result being rated or shared: one of the user's saved checks, or a recent guest check."""
    if check_id is not None:
        c = db.get(Check, check_id)
        if u is None or c is None or c.user_id != u.id:
            raise HTTPException(404, "We couldn't find that check.")
        return c, check_out(c)
    out = _guest_result(result_key)
    if out is None:
        raise HTTPException(410, "This result has expired. Run the check again to rate or share it.")
    return None, out


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    text: str = Field(max_length=8000)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=chat.MAX_MESSAGE)
    turns: list[ChatTurn] = Field(default_factory=list, max_length=12)   # kept in the browser, not stored here
    has_result: bool = False


class ChatExplainIn(BaseModel):
    check_id: int | None = None
    result_key: str | None = Field(None, max_length=64)
    question: str = Field(default="", max_length=500)


def _chat_throttle(u: User | None, request: Request):
    throttle(f"chat:{u.id if u else 'guest:' + _client_ip(request)}", 20, 60)


@app.post("/api/chat/understand")
def chat_understand(body: ChatIn, request: Request, u: User | None = Depends(optional_user)):
    """What the visitor wants, and the full statement to check. The check itself is /api/verify."""
    if language.uses_other_alphabet(body.message):
        raise HTTPException(422, f"{language.ENGLISH_ONLY} Please write your message in English.")
    _chat_throttle(u, request)
    return chat.understand(body.message, [turn.model_dump() for turn in body.turns], body.has_result)


@app.post("/api/chat/explain")
def chat_explain(body: ChatExplainIn, request: Request, u: User | None = Depends(optional_user),
                 db: Session = Depends(get_db)):
    """A finished check in plain words. The result is read here, never taken from the browser."""
    _chat_throttle(u, request)
    _, out = _owned_result(db, u, body.check_id, body.result_key)
    text, written = chat.explain(out, out["answer"], out["answer_tone"], body.question)
    return {"text": text, "written_by_ai": written}


class FeedbackIn(BaseModel):
    check_id: int | None = None
    result_key: str | None = Field(None, max_length=64)
    vote: str = Field(pattern="^(up|down)$")
    comment: str | None = Field(None, max_length=500)


@app.post("/api/feedback")
def feedback(body: FeedbackIn, request: Request, u: User | None = Depends(optional_user),
             db: Session = Depends(get_db)):
    """Thumbs up or down on an answer. Voting again on the same result changes the vote."""
    throttle(f"feedback:{_client_ip(request)}", 20, 60)
    c, out = _owned_result(db, u, body.check_id, body.result_key)
    if c is not None:
        row = db.scalar(select(Feedback).where(Feedback.check_id == c.id))
    else:
        row = db.scalar(select(Feedback).where(Feedback.result_key == body.result_key))
    if row is None:
        row = Feedback(check_id=c.id if c else None, result_key=None if c else body.result_key,
                       user_id=u.id if u else None)
        db.add(row)
    row.vote = body.vote
    row.comment = (body.comment or "").strip() or None
    row.answer = str(out.get("answer") or "")[:60]
    row.text = str(out.get("text") or "")[:2000]
    row.created = time.time()
    db.commit()
    return {"ok": True, "vote": row.vote}


class ShareIn(BaseModel):
    check_id: int | None = None
    result_key: str | None = Field(None, max_length=64)


_PRIVATE_FIELDS = {"id", "guest", "result_key", "timing"}


@app.post("/api/share")
def share(body: ShareIn, request: Request, u: User | None = Depends(optional_user),
          db: Session = Depends(get_db)):
    """A public link to a frozen copy of one result. Sharing the same result twice gives the same link."""
    throttle(f"share:{_client_ip(request)}", 10, 60)
    c, out = _owned_result(db, u, body.check_id, body.result_key)
    if c is not None:
        row = db.scalar(select(SharedResult).where(SharedResult.check_id == c.id))
    else:
        row = db.scalar(select(SharedResult).where(SharedResult.result_key == body.result_key))
    if row is None:
        payload = {k: v for k, v in out.items() if k not in _PRIVATE_FIELDS}
        if (payload.get("source") or {}).get("info"):   # when a photo was taken stays with its owner
            payload["source"] = {k: v for k, v in payload["source"].items() if k != "info"}
        row = SharedResult(token=secrets.token_urlsafe(12), check_id=c.id if c else None,
                           result_key=None if c else body.result_key, payload=payload)
        db.add(row); db.commit()
    return {"token": row.token, "path": f"/r/{row.token}"}


@app.get("/api/shared/{token}")
def shared(token: str, db: Session = Depends(get_db)):
    row = db.get(SharedResult, token[:32])
    if row is None:
        raise HTTPException(404, "This shared result doesn't exist or was deleted.")
    row.views = (row.views or 0) + 1
    db.commit()
    return {**row.payload, "shared": {"token": row.token, "created": row.created, "views": row.views}}


def _delete_user(db: Session, u: User):
    """Remove an account and everything tied to it (SQLite doesn't cascade)."""
    _forget_checks(db, db.scalars(select(Check.id).where(Check.user_id == u.id)))
    db.execute(delete(Feedback).where(Feedback.user_id == u.id))
    db.execute(delete(PasswordReset).where(PasswordReset.user_id == u.id))
    db.execute(update(CheckEvent).where(CheckEvent.user_id == u.id).values(user_id=None))
    db.execute(update(ContactMessage).where(ContactMessage.user_id == u.id).values(user_id=None))
    db.delete(u); db.commit()


def _forget_checks(db: Session, check_ids):
    """Deleting a check also deletes its share link and feedback (SQLite doesn't cascade)."""
    ids = list(check_ids)
    if ids:
        db.execute(delete(SharedResult).where(SharedResult.check_id.in_(ids)))
        db.execute(delete(Feedback).where(Feedback.check_id.in_(ids)))


@app.get("/api/history")
def history(offset: int = 0, limit: int = 50, u: User = Depends(current_user), db: Session = Depends(get_db)):
    limit, offset = max(1, min(limit, 100)), max(0, offset)
    rows = db.scalars(select(Check).where(Check.user_id == u.id).order_by(Check.id.desc()).limit(limit).offset(offset))
    return [check_out(c) for c in rows]


def _own_check(db: Session, u: User, cid: int) -> Check:
    c = db.get(Check, cid)
    if c is None or c.user_id != u.id:
        raise HTTPException(404, "Check not found.")
    return c


@app.get("/api/history/{cid}")
def history_item(cid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    c = _own_check(db, u, cid)
    out = check_out(c)
    link = next((i.url for i in c.inputs if i.kind == "url"), None)
    return {**out, "link": link, "checked_text": next((i.content for i in c.inputs if i.content), "")[:8000]}


@app.post("/api/history/{cid}/recheck")
def recheck(cid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    """Run the same check again (news and evidence change), saved as a new check."""
    c = _own_check(db, u, cid)
    throttle(f"verify:{u.id}", 6, 60)
    started = time.perf_counter()
    first = c.inputs[0] if c.inputs else None
    if first is None or not (first.url or first.content):
        raise HTTPException(422, "This check can't be run again.")
    try:
        if first.kind == "url":
            kind, content, result, extra = _analyze(first.url, "", "")
        elif first.kind == "image":
            kind, content, result, extra = _recheck_image(c, first)
        elif (c.result or {}).get("question"):     # from the chat: the text is a question, not a claim
            if not c.result.get("reply"):
                raise HTTPException(422, "Please ask this question again on the Verify page.")
            kind, content, result, extra = _analyze("", c.result["reply"], question=c.result["question"])
        else:
            kind, content, result, extra = _analyze("", first.content, "")
    except HTTPException:
        raise
    except Exception as error:
        logging.exception("Unexpected error while re-checking")
        _log_event(db, kind=first.kind, guest=False, user_id=u.id, ok=False)
        raise HTTPException(503, "Verification is temporarily unavailable. Please try again later.") from error
    return check_out(_save_check(db, u, kind, content, result, extra, started))


def _recheck_image(c: Check, first: CheckInput):
    """The image isn't kept, so its words are checked again and the photo matches are carried over."""
    old = (c.result or {}).get("source") or {}
    photo = old.get("photo") or {}
    if not (c.result or {}).get("claims") and photo.get("matches"):
        raise HTTPException(422, "This image had no words to check, and we don't keep images. "
                                 "Upload it again to look for the photo.")
    result = analyze_text(first.content)
    result["source"] = {"type": "image", "text": old.get("text", first.content), "caption": old.get("caption", ""),
                        "info": old.get("info") or {},
                        "note": "We re-checked the words from your image. The image itself is not kept, "
                                "so the photo was not searched again."}
    if photo:
        _apply_photo(result, first.content, photo.get("matches") if photo.get("searched") else None)
    return "image", first.content, result, first.mime


@app.delete("/api/history/{cid}")
def delete_check(cid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    c = db.get(Check, cid)
    if c and c.user_id == u.id:
        _forget_checks(db, [c.id])
        db.delete(c); db.commit()
    return {"ok": True}


@app.get("/api/stats")
def stats(u: User = Depends(current_user), db: Session = Depends(get_db)):
    # Counted from the answers users saw (not the old style-classifier verdict column).
    tones = dict.fromkeys(ANSWER_TONES, 0)
    for result in db.scalars(select(Check.result).where(Check.user_id == u.id)):
        tones[answer_of(result or {})[1]] += 1
    recent = db.scalars(select(Check).where(Check.user_id == u.id).order_by(Check.id.desc()).limit(5))
    return {"total": sum(tones.values()), **tones, "answers": tones, "recent": [check_out(c) for c in recent]}


# ---------- Password reset ----------
RESET_SECONDS = 30 * 60


class ForgotIn(BaseModel):
    email: str = Field(min_length=3, max_length=120)


class ResetIn(BaseModel):
    token: str = Field(min_length=20, max_length=100)
    password: str = Field(min_length=8, max_length=128)


def _public_url(request: Request) -> str:
    """The site's public address for links in emails (PUBLIC_URL, else the address the request came to)."""
    if os.getenv("PUBLIC_URL"):
        return os.getenv("PUBLIC_URL").rstrip("/")
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or "localhost"
    scheme = request.headers.get("x-forwarded-proto") or request.url.scheme
    return f"{scheme}://{host}"


@app.post("/api/password/forgot")
def forgot_password(body: ForgotIn, request: Request, db: Session = Depends(get_db)):
    """Email a one-time reset link. The answer is the same whether or not the account exists."""
    ip = request.client.host if request.client else "unknown"
    email = body.email.strip().casefold()
    throttle(f"forgot:{ip}", 5, 900)
    throttle(f"forgot:{sha(email)}", 3, 3600)
    u = db.scalar(select(User).where(func.lower(User.email) == email))
    if u and not u.disabled:
        db.execute(delete(PasswordReset).where(PasswordReset.user_id == u.id))
        token = secrets.token_urlsafe(32)
        db.add(PasswordReset(token_hash=sha(token), user_id=u.id, expires=time.time() + RESET_SECONDS))
        db.commit()
        # The token goes after # so it never reaches server logs or other sites as a referrer.
        link = f"{_public_url(request)}/reset#{token}"
        body_text = (
            f"Hello {u.name},\n\nSomeone (hopefully you) asked to reset your Verify AI password.\n"
            f"Open this link within 30 minutes to choose a new one:\n\n{link}\n\n"
            "If you didn't ask for this, you can ignore this email; your password stays the same.\n\n- Verify AI")
        if not mailer.send(u.email, "Reset your Verify AI password", body_text):
            logging.warning("Email is not set up (SMTP_* in backend/.env). Reset link for user %s, "
                            "valid 30 minutes; send it to them yourself: %s", u.id, link)
    return {"ok": True}


@app.post("/api/password/reset")
def reset_password(body: ResetIn, request: Request, resp: Response, db: Session = Depends(get_db)):
    ip = request.client.host if request.client else "unknown"
    throttle(f"reset:{ip}", 10, 900)
    row = db.get(PasswordReset, sha(body.token))
    if row is None or row.expires < time.time():
        if row:
            db.delete(row); db.commit()
        raise HTTPException(400, "This reset link has expired or was already used. Please ask for a new one.")
    u = db.get(User, row.user_id)
    u.pw_hash = hash_pw(body.password)
    db.execute(delete(PasswordReset).where(PasswordReset.user_id == u.id))
    db.execute(delete(UserSession).where(UserSession.user_id == u.id))   # log out everywhere else
    db.commit()
    start_session(resp, db, u.id)
    return user_out(u)


# ---------- Admin ----------
def _day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


def _percentile(values, share):
    values = sorted(values)
    return round(values[min(len(values) - 1, int(share * len(values)))], 2) if values else None


def _system_status():
    root = Path(__file__).parent
    disk = shutil.disk_usage(root)
    db_file = Path(engine.url.database).resolve() if engine.url.drivername.startswith("sqlite") and engine.url.database else None
    backups = Path(os.getenv("BACKUP_DIR") or Path.home() / "Backups" / "Verify-AI")
    newest = max(backups.glob("verify-*.db*"), key=lambda f: f.stat().st_mtime, default=None) if backups.is_dir() else None
    local = detector.wikilocal.get()
    return {
        "uptime_seconds": round(time.time() - STARTED),
        "models_loaded": detector._nli_clf is not None,
        "trained_wikipedia_model": bool(detector.WIKI_NLI_MODEL),
        "image_reading": ocr.available(),
        "photo_library": photos.status(),
        "web_search": bool(detector.WEB_SEARCH),
        "email": mailer.configured(),
        "wikipedia_local": {"snapshot": local.snapshot, "pages": local.pages} if local else None,
        "disk_free_gb": round(disk.free / 1e9, 1),
        "database_mb": round(db_file.stat().st_size / 1e6, 1) if db_file and db_file.exists() else None,
        "last_backup": newest.stat().st_mtime if newest else None,
    }


@app.get("/api/admin/overview")
def admin_overview(days: int = 30, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    days = max(1, min(days, 365))
    since = time.time() - days * 86400
    events = list(db.scalars(select(CheckEvent).where(CheckEvent.created >= since)))
    done = [e for e in events if e.ok]
    per_day = {}
    for offset in range(days - 1, -1, -1):
        per_day[_day(time.time() - offset * 86400)] = {"users": 0, "guests": 0, "errors": 0}
    for e in events:
        bucket = per_day.setdefault(_day(e.created), {"users": 0, "guests": 0, "errors": 0})
        bucket["errors" if not e.ok else "guests" if e.guest else "users"] += 1
    count = lambda rows, key: {value: sum(1 for r in rows if getattr(r, key) == value)
                               for value in sorted({getattr(r, key) for r in rows if getattr(r, key)})}
    seconds = [e.seconds for e in done if e.seconds is not None]
    votes = dict(db.execute(select(Feedback.vote, func.count()).where(Feedback.created >= since).group_by(Feedback.vote)).all())
    return {
        "days": days,
        "checks": {"total": len(events), "ok": len(done), "errors": len(events) - len(done),
                   "guests": sum(1 for e in done if e.guest), "users": sum(1 for e in done if not e.guest),
                   "active_users": len({e.user_id for e in done if e.user_id})},
        "per_day": [{"day": day, **values} for day, values in sorted(per_day.items())][-days:],
        "kinds": count(done, "kind"),
        "answers": count(done, "tone"),
        "seconds": {"average": round(sum(seconds) / len(seconds), 2) if seconds else None,
                    "p90": _percentile(seconds, 0.9)},
        "users": {"total": db.scalar(select(func.count()).select_from(User)),
                  "new": db.scalar(select(func.count()).select_from(User).where(User.created >= since))},
        "saved_checks": db.scalar(select(func.count()).select_from(Check)),
        "feedback": {"up": votes.get("up", 0), "down": votes.get("down", 0),
                     "unreviewed_down": db.scalar(select(func.count()).select_from(Feedback)
                                                  .where(Feedback.vote == "down", Feedback.reviewed.is_(None)))},
        "shares": {"links": db.scalar(select(func.count()).select_from(SharedResult)),
                   "views": db.scalar(select(func.coalesce(func.sum(SharedResult.views), 0)))},
    }


def _feedback_rows(db: Session, status: str, vote: str, limit: int, offset: int):
    query = select(Feedback).order_by(Feedback.created.desc())
    if status == "unreviewed":
        query = query.where(Feedback.reviewed.is_(None))
    elif status == "reviewed":
        query = query.where(Feedback.reviewed.is_not(None))
    if vote in ("up", "down"):
        query = query.where(Feedback.vote == vote)
    return list(db.scalars(query.limit(limit).offset(offset)))


def _feedback_out(db: Session, f: Feedback):
    check = db.get(Check, f.check_id) if f.check_id else None
    claims = [{"claim": c.get("claim", "")[:300], "label": c.get("label")} for c in ((check.result or {}).get("claims") or [])][:12] if check else []
    return {"id": f.id, "created": f.created, "vote": f.vote, "comment": f.comment, "answer": f.answer,
            "text": f.text, "kind": check.input_type if check else None, "guest": f.user_id is None,
            "claims": claims, "reviewed": f.reviewed}


@app.get("/api/admin/feedback")
def admin_feedback(status: str = "unreviewed", vote: str = "down", limit: int = 50, offset: int = 0,
                   _: User = Depends(admin_user), db: Session = Depends(get_db)):
    limit, offset = max(1, min(limit, 200)), max(0, offset)
    return [_feedback_out(db, f) for f in _feedback_rows(db, status, vote, limit, offset)]


class ReviewIn(BaseModel):
    reviewed: bool = True


@app.post("/api/admin/feedback/{fid}/review")
def admin_review(fid: int, body: ReviewIn, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    f = db.get(Feedback, fid)
    if f is None:
        raise HTTPException(404, "Feedback not found.")
    f.reviewed = time.time() if body.reviewed else None
    db.commit()
    return {"ok": True, "reviewed": f.reviewed}


@app.get("/api/admin/feedback/export")
def admin_export(vote: str = "down", _: User = Depends(admin_user), db: Session = Depends(get_db)):
    """Feedback as JSON Lines: one example per line, to study mistakes or build training data."""
    rows = _feedback_rows(db, "all", vote, 100_000, 0)
    lines = "\n".join(json.dumps({k: v for k, v in _feedback_out(db, f).items() if k != "guest"}, ensure_ascii=False)
                      for f in rows)
    return Response(lines + ("\n" if lines else ""), media_type="application/x-ndjson", headers={
        "Content-Disposition": f'attachment; filename="verify-ai-feedback-{vote}-{_day(time.time())}.jsonl"'})


# ---------- Contact form ----------
CONTACT_TOPICS = ("wrong-answer", "bug", "privacy", "idea", "other")


class ContactIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    email: str = Field(min_length=3, max_length=120, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    topic: str = Field(pattern="^(" + "|".join(CONTACT_TOPICS) + ")$")
    message: str = Field(min_length=10, max_length=3000)
    website: str = Field(default="", max_length=200)   # hidden field: only bots fill it in


@app.post("/api/contact")
def contact(body: ContactIn, request: Request, u: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    ip = request.client.host if request.client else "unknown"
    throttle(f"contact:{ip}", 3, 600)
    if body.website.strip():
        return {"ok": True}          # a bot: pretend it worked, store nothing
    m = ContactMessage(user_id=u.id if u else None, name=body.name.strip(), email=body.email.strip(),
                       topic=body.topic, message=body.message.strip())
    db.add(m); db.commit()
    for admin in sorted(_admin_emails()):
        mailer.send(admin, f"Verify AI: new message ({body.topic})",
                    f"From: {m.name} <{m.email}>\nTopic: {m.topic}\n\n{m.message}\n\nRead it on the admin page: "
                    f"{_public_url(request)}/admin")
    return {"ok": True}


@app.get("/api/admin/messages")
def admin_messages(status: str = "open", _: User = Depends(admin_user), db: Session = Depends(get_db)):
    query = select(ContactMessage).order_by(ContactMessage.created.desc()).limit(200)
    if status == "open":
        query = query.where(ContactMessage.handled.is_(None))
    elif status == "handled":
        query = query.where(ContactMessage.handled.is_not(None))
    return [{"id": m.id, "created": m.created, "name": m.name, "email": m.email, "topic": m.topic,
             "message": m.message, "signed_in": m.user_id is not None, "handled": m.handled}
            for m in db.scalars(query)]


class HandledIn(BaseModel):
    handled: bool = True


@app.post("/api/admin/messages/{mid}/handled")
def admin_message_handled(mid: int, body: HandledIn, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    m = db.get(ContactMessage, mid)
    if m is None:
        raise HTTPException(404, "Message not found.")
    m.handled = time.time() if body.handled else None
    db.commit()
    return {"ok": True, "handled": m.handled}


@app.delete("/api/admin/messages/{mid}")
def admin_message_delete(mid: int, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    m = db.get(ContactMessage, mid)
    if m:
        db.delete(m); db.commit()
    return {"ok": True}


# ---------- Admin: users ----------
@app.get("/api/admin/users")
def admin_users(q: str = "", limit: int = 50, offset: int = 0, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    limit, offset = max(1, min(limit, 200)), max(0, offset)
    counts = (select(Check.user_id, func.count().label("n"), func.max(Check.created).label("last"))
              .group_by(Check.user_id).subquery())
    query = (select(User, counts.c.n, counts.c.last).outerjoin(counts, counts.c.user_id == User.id)
             .order_by(User.created.desc()))
    if q.strip():
        like = f"%{q.strip().casefold()}%"
        query = query.where(func.lower(User.email).like(like) | func.lower(User.name).like(like))
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.execute(query.limit(limit).offset(offset)).all()
    return {"total": total, "users": [
        {"id": u.id, "name": u.name, "email": u.email, "created": u.created, "checks": n or 0,
         "last_check": last, "disabled": bool(u.disabled), "is_admin": is_admin(u)} for u, n, last in rows]}


class DisableIn(BaseModel):
    disabled: bool = True


def _other_user(db: Session, me: User, uid: int) -> User:
    target = db.get(User, uid)
    if target is None:
        raise HTTPException(404, "Account not found.")
    if target.id == me.id:
        raise HTTPException(400, "You can't do this to your own account here. Use Profile & security.")
    if is_admin(target):
        raise HTTPException(400, "Remove this account from ADMIN_EMAILS first.")
    return target


@app.post("/api/admin/users/{uid}/disable")
def admin_disable(uid: int, body: DisableIn, me: User = Depends(admin_user), db: Session = Depends(get_db)):
    target = _other_user(db, me, uid)
    target.disabled = body.disabled
    if body.disabled:
        db.execute(delete(UserSession).where(UserSession.user_id == target.id))    # log them out now
        db.execute(delete(PasswordReset).where(PasswordReset.user_id == target.id))
    db.commit()
    return {"ok": True, "disabled": target.disabled}


@app.delete("/api/admin/users/{uid}")
def admin_delete_user(uid: int, me: User = Depends(admin_user), db: Session = Depends(get_db)):
    _delete_user(db, _other_user(db, me, uid))
    return {"ok": True}


# ---------- Admin: share links ----------
@app.get("/api/admin/shares")
def admin_shares(limit: int = 100, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    limit = max(1, min(limit, 500))
    rows = db.execute(select(SharedResult, User.email).outerjoin(Check, Check.id == SharedResult.check_id)
                      .outerjoin(User, User.id == Check.user_id)
                      .order_by(SharedResult.created.desc()).limit(limit)).all()
    out = []
    for share, email in rows:
        payload = share.payload or {}
        out.append({"token": share.token, "created": share.created, "views": share.views,
                    "answer": answer_of(payload)[0], "tone": answer_of(payload)[1],
                    "text": (payload.get("text") or "")[:300], "owner": email or "Guest"})
    return out


@app.delete("/api/admin/shares/{token}")
def admin_revoke_share(token: str, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    share = db.get(SharedResult, token)
    if share:
        db.delete(share); db.commit()
    return {"ok": True}


# ---------- Admin: system ----------
@app.get("/api/admin/system")
def admin_system(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    failed = db.scalars(select(CheckEvent).where(CheckEvent.ok.is_(False)).order_by(CheckEvent.created.desc()).limit(20))
    return {**_system_status(),
            "models": {"standard": detector.NLI_MODEL,
                       "wikipedia": Path(detector.WIKI_NLI_MODEL).name if detector.WIKI_NLI_MODEL else None},
            "settings": dict(SETTINGS),
            "recent_failures": [{"created": e.created, "kind": e.kind, "guest": e.guest} for e in failed]}


class SettingsIn(BaseModel):
    web_search: bool | None = None
    guest_checks: bool | None = None


@app.post("/api/admin/settings")
def admin_settings(body: SettingsIn, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    changes = {key: value for key, value in body.model_dump().items() if value is not None}
    for key, value in changes.items():
        row = db.get(AppSetting, key) or AppSetting(key=key, value="")
        row.value = "1" if value else "0"
        db.add(row)
    db.commit()
    _apply_settings(changes)
    return dict(SETTINGS)


# Built React app: copied in by the Dockerfile, or frontend/dist when the Mac is the server.
DIST = Path(os.getenv("VERIFY_STATIC_DIR") or Path(__file__).parent / "static")
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"])  # HEAD: uptime monitors, link previews
    def spa(path: str, db: Session = Depends(get_db)):
        if path.startswith("api/"):
            raise HTTPException(404)
        match = re.fullmatch(r"r/([A-Za-z0-9_-]{8,32})", path)
        if match:
            return _shared_page(db, match.group(1))
        f = (DIST / path).resolve()
        return FileResponse(f if path and f.is_file() and DIST.resolve() in f.parents else DIST / "index.html")

    def _shared_page(db: Session, token: str):
        """index.html with the answer in its link-preview tags, so WhatsApp and others show it."""
        page = (DIST / "index.html").read_text()
        row = db.get(SharedResult, token)
        if row is None:
            return HTMLResponse(page)
        answer = row.payload.get("answer") or "Verify AI result"
        claim = re.sub(r"\s+", " ", str(row.payload.get("text") or "")).strip()
        summary = (row.payload.get("plain") or {}).get("summary") or ""
        title = escape(f"{answer}: {claim[:80]}{'…' if len(claim) > 80 else ''} | Verify AI")
        about = escape(f"{summary} Checked by Verify AI against Wikipedia and trusted news.".strip())
        tags = (f'<meta property="og:title" content="{title}"><meta property="og:description" content="{about}">'
                f'<meta property="og:type" content="article"><meta property="og:site_name" content="Verify AI">'
                f'<meta name="twitter:card" content="summary">')
        # Function replacements: a backslash in the claim must not be read as a regex group.
        page = re.sub(r"<title>.*?</title>", lambda _: f"<title>{title}</title>", page, count=1, flags=re.S)
        page = re.sub(r'<meta name="description" content="[^"]*">',
                      lambda _: f'<meta name="description" content="{about}">', page, count=1)
        return HTMLResponse(page.replace("</head>", tags + "</head>", 1))
