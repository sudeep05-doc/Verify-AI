"""Verify AI API: accounts, text and news-link verification, history, stats."""
import hashlib, logging, os, re, secrets, threading, time
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
import article as articles
import detector
from auth import check_pw, hash_pw, throttle
from db import Base, engine, get_db
from models import Check, CheckInput, GuestUsage, User, UserSession

Base.metadata.create_all(engine)  # add Alembic migrations once the schema stabilises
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


@app.on_event("startup")
def warm_models():
    # Load the NLI and style models in the background so the first check is not slow.
    if os.getenv("FACTCHECK_WARMUP", "1") != "0":
        threading.Thread(target=detector.warm_up, daemon=True).start()


class SignupIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    email: str = Field(max_length=120)
    password: str = Field(min_length=8, max_length=128)

class LoginIn(BaseModel):
    email: str = Field(max_length=120)
    password: str = Field(max_length=128)

MIN_TEXT = 30


class VerifyIn(BaseModel):
    # Either text to check or a link to a news article.
    text: str | None = Field(default=None, max_length=8000)
    url: str | None = Field(default=None, max_length=2000)

class NameIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)

class PasswordIn(BaseModel):
    current: str = Field(max_length=128)
    new: str = Field(min_length=8, max_length=128)

class ConfirmIn(BaseModel):
    password: str = Field(max_length=128)


def user_out(u): return {"id": u.id, "name": u.name, "email": u.email}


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
            return db.get(User, s.user_id)
    raise HTTPException(401, "Please log in.")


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
    remaining = 0 if blocked else max(0, GUEST_FREE_CHECKS - used)
    return {"limit": GUEST_FREE_CHECKS, "used": min(used, GUEST_FREE_CHECKS), "remaining": remaining}, (browser_key, ip_key)


def _count_guest_check(db: Session, keys):
    for key in keys:
        row = db.get(GuestUsage, key) or GuestUsage(key=key, count=0)
        row.count += 1
        row.updated = time.time()
        db.add(row)
    db.commit()


def check_out(c: Check):
    text = next((i.content for i in c.inputs if i.kind == "text"), "")
    if not text:
        # Link checks are listed by the article's headline (or the link itself).
        link = next((i.url for i in c.inputs if i.kind == "url"), "")
        text = (c.result.get("source") or {}).get("title") or link or ""
    return {"id": c.id, "created": c.created, "input_type": c.input_type, "text": text, **c.result}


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
    title = page.title.strip()
    if title and title[-1] not in ".!?":
        title += "."
    result = detector.analyze(f"{title}\n\n{page.text}" if title else page.text)
    headline = detector.headline_check(page.title, page.text)
    source = page.to_dict()
    source["headline"] = headline
    if signal := _headline_signal(headline):
        source["signals"] = [signal, *source["signals"]]
    result["source"] = source
    return page, result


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
    db.delete(u); db.commit()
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
        if not url and len(text) < MIN_TEXT:
            raise HTTPException(422, f"Please enter at least {MIN_TEXT} characters, or a news link.")
        if u is None:
            return verify_as_guest(url, text, request, response, db)
        throttle(f"verify:{u.id}", 6, 60)
        # Sync endpoint: runs in a worker thread.
        if url:
            page, result = analyze_link(url)
            kind, inputs = "url", [CheckInput(kind="url", url=page.final_url, content=page.text)]
        else:
            result = detector.analyze(text)
            kind, inputs = "text", [CheckInput(kind="text", content=text)]
        c = Check(user_id=u.id, input_type=kind, verdict=result["verdict"], probability=result["probability"],
                  result=result, inputs=inputs)
        db.add(c); db.commit()
        return check_out(c)
    except HTTPException:
        raise
    except Exception as error:
        logging.exception("Unexpected error while verifying text")
        try:
            db.rollback()
        except Exception:
            logging.exception("Failed to roll back the verification transaction")
        raise HTTPException(
            status_code=503,
            detail="Verification is temporarily unavailable. Please try again later.",
        ) from error


def _analyze(url: str, text: str):
    if url:
        page, result = analyze_link(url)
        return "url", page.text, result
    return "text", text, detector.analyze(text)


def verify_as_guest(url: str, text: str, request: Request, response: Response, db: Session):
    """Free checks without an account: not saved to any history, limited per browser and IP."""
    status, keys = guest_status(request, response, db)
    if status["remaining"] <= 0:
        raise HTTPException(403, GUEST_LIMIT_MESSAGE)
    ip = request.client.host if request.client else "unknown"
    throttle(f"verify:guest:{ip}", 6, 60)
    kind, content, result = _analyze(url, text)
    # Only successful checks count, so a broken link doesn't use up a free check.
    _count_guest_check(db, keys)
    left = status["remaining"] - 1
    shown = content if kind == "text" else (result.get("source") or {}).get("title") or url
    return {
        "id": None, "created": time.time(), "input_type": kind, "text": shown, **result,
        "guest": {"limit": GUEST_FREE_CHECKS, "used": GUEST_FREE_CHECKS - left, "remaining": left},
    }


@app.get("/api/history")
def history(u: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Check).where(Check.user_id == u.id).order_by(Check.id.desc()).limit(50))
    return [check_out(c) for c in rows]


@app.delete("/api/history/{cid}")
def delete_check(cid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    c = db.get(Check, cid)
    if c and c.user_id == u.id:
        db.delete(c); db.commit()
    return {"ok": True}


@app.get("/api/stats")
def stats(u: User = Depends(current_user), db: Session = Depends(get_db)):
    q = select(func.count()).select_from(Check).where(Check.user_id == u.id)
    recent = db.scalars(select(Check).where(Check.user_id == u.id).order_by(Check.id.desc()).limit(5))
    return {"total": db.scalar(q), "fake": db.scalar(q.where(Check.verdict == "Likely fake")),
            "real": db.scalar(q.where(Check.verdict == "Likely real")), "recent": [check_out(c) for c in recent]}


DIST = Path(__file__).parent / "static"  # built React app (copied in by the Dockerfile)
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = (DIST / path).resolve()
        return FileResponse(f if path and f.is_file() and DIST.resolve() in f.parents else DIST / "index.html")
