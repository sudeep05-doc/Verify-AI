"""FactChecker.ai API: accounts, text verification, history, stats."""
import hashlib, logging, os, re, secrets, threading, time
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
import detector
from auth import check_pw, hash_pw, throttle
from db import Base, engine, get_db
from models import Check, CheckInput, User, UserSession

Base.metadata.create_all(engine)  # add Alembic migrations once the schema stabilises
SESSION_SECONDS = 14 * 86400
SECURE_COOKIE = os.getenv("COOKIE_SECURE") == "1"
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
app = FastAPI(title="FactChecker.ai")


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

class VerifyIn(BaseModel):
    text: str = Field(min_length=30, max_length=8000)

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


def check_out(c: Check):
    text = next((i.content for i in c.inputs if i.kind == "text"), "")
    return {"id": c.id, "created": c.created, "input_type": c.input_type, "text": text, **c.result}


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


@app.post("/api/verify")
def verify(body: VerifyIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    try:
        throttle(f"verify:{u.id}", 6, 60)
        text = body.text.strip()
        result = detector.analyze(text)  # sync endpoint: runs in a worker thread
        c = Check(user_id=u.id, input_type="text", verdict=result["verdict"], probability=result["probability"],
                  result=result, inputs=[CheckInput(kind="text", content=text)])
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
