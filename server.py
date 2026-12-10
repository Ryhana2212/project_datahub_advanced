import json
import logging
import os
import random
import re
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Literal, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession
from starlette.middleware.sessions import SessionMiddleware

from auth import hash_password, verify_password
from db import Conversation, LoginAttempt, Message, TokenUsage, User, engine, init_db, utc_now

load_dotenv()

BASE_DIR = Path(__file__).parent
MODEL = os.getenv("MODEL", "anthropic/claude-haiku-5.5")
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", MODEL)  # can be a cheaper model
MAX_QUESTION_CHARS = 2000
MAX_SUMMARY_CHARS = 3000
MAX_SUMMARY_WORDS = 250
MAX_HISTORY_MESSAGES = 4
MAX_UNSUMMARIZED_MESSAGES = 8       # older messages are folded into the summary once more than this are unfolded
MAX_AGENT_STEPS = 4                 # model calls allowed for one question, including tool steps
SESSION_SECRET = os.getenv("SESSION_SECRET")
SESSION_MAX_AGE = 60 * 60 * 24 * 14  # two weeks
LOGIN_MAX_FAILURES = 6              # per email address
LOGIN_MAX_FAILURES_PER_IP = 20      # per IP address, so one person can't lock out many accounts
LOGIN_WINDOW = timedelta(minutes=15)
TOKEN_LIMIT_PER_DAY = 50_000        # tokens (prompt + reply) each account may use per day, UTC

if not SESSION_SECRET:
    raise RuntimeError("SESSION_SECRET is not set. Add it to your .env file.")

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

template = (BASE_DIR / "prompts" / "tutor.md").read_text(encoding="utf-8")
glossary = json.loads((BASE_DIR / "glossary.json").read_text(encoding="utf-8"))
definitions = json.loads((BASE_DIR / "definitions.json").read_text(encoding="utf-8"))
quizzes = json.loads((BASE_DIR / "quizzes.json").read_text(encoding="utf-8"))

init_db()

app = FastAPI()
logger = logging.getLogger(__name__)

# The page may be opened as localhost or 127.0.0.1 while API_BASE_URL uses
# localhost. Browsers treat those as different origins and preflight JSON POSTs.
local_origins = ["http://localhost:8000", "http://127.0.0.1:8000"]
configured_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", "").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys(local_origins + configured_origins)),
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
    allow_credentials=True,  # needed so the browser sends the login cookie
)
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    max_age=SESSION_MAX_AGE,
    same_site="lax",
    https_only=True,  # set to True once the site is served over HTTPS
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str
    summary: str = ""
    history: List[Turn] = Field(default_factory=list, max_length=40)


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[int] = None


class SummarizeRequest(BaseModel):
    summary: str = ""
    messages: List[Turn] = Field(..., max_length=40)


class Credentials(BaseModel):
    email: str = Field(..., max_length=255)
    password: str = Field(..., min_length=8)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        value = value.strip().lower()
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("Enter a valid email address.")
        return value

    @field_validator("password")
    @classmethod
    def check_password_bytes(cls, value: str) -> str:
        # bcrypt ignores anything past 72 bytes, so reject longer passwords.
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be 72 bytes or fewer.")
        return value


def current_user_id(request: Request) -> int:
    user_id = request.session.get("user_id")
    if user_id is None:
        raise HTTPException(status_code=401, detail="Please log in to use the tutor.")
    return user_id


# ---------- Token limit ----------

def today_start() -> datetime:
    return utc_now().replace(hour=0, minute=0, second=0, microsecond=0)


def reset_timestamp() -> str:
    # The next midnight UTC, as an ISO timestamp the browser can convert to local time.
    return (today_start() + timedelta(days=1)).isoformat() + "Z"


def tokens_used_today(user_id: int) -> int:
    with DBSession(engine) as db:
        total = (
            db.query(func.coalesce(func.sum(TokenUsage.tokens), 0))
            .filter(TokenUsage.user_id == user_id, TokenUsage.created_at >= today_start())
            .scalar()
        )
    return int(total or 0)


def token_limit_response(user_id: int) -> Optional[JSONResponse]:
    if tokens_used_today(user_id) >= TOKEN_LIMIT_PER_DAY:
        return JSONResponse(
            status_code=429,
            content={
                "error": f"You've used your {TOKEN_LIMIT_PER_DAY:,} tokens for today.",
                "resets_at": reset_timestamp(),
            },
        )
    return None


def record_usage(user_id: int, response) -> None:
    usage = getattr(response, "usage", None)
    total = getattr(usage, "total_tokens", None) if usage else None
    if not total:
        return
    with DBSession(engine) as db:
        db.add(TokenUsage(user_id=user_id, tokens=total))
        db.commit()


# ---------- Model calls ----------

SUMMARY_PROMPT = """You maintain a running summary of a psychology tutoring conversation. The tutor reads it later for context.

Current summary:
{current}

New messages to fold in:
{transcript}

Write an updated summary under {words} words. Always keep:
- every question the learner asked, in order, in short form (the first question must stay)
- the topics covered, and the English terms with their Arabic renderings
- examples the tutor used
- anything the learner asked for or is still working on
- any correction the tutor made

If space is tight, drop older detail first. Output only the summary."""


def summarize_messages(current: str, turns: List[Turn], user_id: int) -> str:
    transcript = "\n".join(
        f"{'Learner' if t.role == 'user' else 'Tutor'}: {t.content[:MAX_QUESTION_CHARS]}"
        for t in turns
    )
    prompt = SUMMARY_PROMPT.format(
        current=current.strip() or "(none yet)",
        transcript=transcript,
        words=MAX_SUMMARY_WORDS,
    )
    response = client.chat.completions.create(
        model=SUMMARY_MODEL,
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    record_usage(user_id, response)
    return (response.choices[0].message.content or "").strip()[:MAX_SUMMARY_CHARS]


# Summaries run in the background. One lock per conversation stops two
# summaries for the same conversation from running at once (single worker only).
_summary_locks: dict[int, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(conversation_id: int) -> threading.Lock:
    with _locks_guard:
        return _summary_locks.setdefault(conversation_id, threading.Lock())


def fold_summary(conversation_id: int, user_id: int) -> None:
    lock = _lock_for(conversation_id)
    if not lock.acquire(blocking=False):
        return  # a summary is already running for this conversation
    try:
        with DBSession(engine) as db:
            conversation = db.get(Conversation, conversation_id)
            summary = conversation.summary or ""
            pending = (
                db.query(Message)
                .filter(
                    Message.conversation_id == conversation_id,
                    Message.id > conversation.summarized_through,
                )
                .order_by(Message.id)
                .all()
            )
            ids = [m.id for m in pending]
            turns = [Turn(role=m.role, content=m.content) for m in pending]

        # Only fold once enough messages have built up.
        if len(turns) <= MAX_UNSUMMARIZED_MESSAGES:
            return
        split = len(turns) - MAX_HISTORY_MESSAGES

        new_summary = summarize_messages(summary, turns[:split], user_id)

        with DBSession(engine) as db:
            conversation = db.get(Conversation, conversation_id)
            conversation.summary = new_summary
            conversation.summarized_through = ids[split - 1]
            db.commit()
    except Exception:
        # Nothing is marked as summarized, so the next message retries.
        logger.exception("Could not update the conversation summary")
    finally:
        lock.release()


def load_context(conversation_id: int, user_id: int) -> tuple[str, List[Turn]]:
    """Return (summary, unsummarized turns). Reads only; summarizing happens in the background."""
    with DBSession(engine) as db:
        conversation = db.get(Conversation, conversation_id)
        summary = conversation.summary or ""
        pending = (
            db.query(Message)
            .filter(
                Message.conversation_id == conversation_id,
                Message.id > conversation.summarized_through,
            )
            .order_by(Message.id)
            .all()
        )
        turns = [Turn(role=m.role, content=m.content) for m in pending]
    return summary, turns


def relevant_glossary(message: str, history: List[Turn]) -> str:
    # Only include glossary terms that appear in the recent conversation.
    # Matches the English term or its Arabic rendering.
    text = (message + " " + " ".join(turn.content for turn in history)).lower()
    lines = [
        f"- {en} -> {ar}"
        for en, ar in glossary.items()
        if en.lower() in text or ar in text
    ]
    return "\n".join(lines) or "(none)"


def build_system_prompt(summary: str, message: str, history: List[Turn]) -> str:
    prompt = template.replace("{{GLOSSARY}}", relevant_glossary(message, history))
    if not summary.strip():
        return prompt
    return (
        prompt
        + "\n\nSummary of the earlier part of this conversation. Use it for context, "
        "but do not repeat it to the learner:\n"
        + summary.strip()[:MAX_SUMMARY_CHARS]
    )


def generate_answer_details(question: str, history: List[Turn], user_id: int, summary: str = "") -> dict:
    """Call the model once, without tools, and return the reply plus token counts and finish_reason."""
    messages = [{"role": "system", "content": build_system_prompt(summary, question, history)}]
    messages += [
        {"role": turn.role, "content": turn.content[:MAX_QUESTION_CHARS]}
        for turn in history
    ]
    messages.append({"role": "user", "content": question})
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=1500,
        messages=messages,
    )
    record_usage(user_id, response)
    usage = getattr(response, "usage", None)
    return {
        "answer": response.choices[0].message.content or "",
        # "stop" means the reply finished; "length" means it hit the token limit.
        "finish_reason": response.choices[0].finish_reason,
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0) if usage else 0,
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
    }


def generate_answer(question: str, history: List[Turn], user_id: int, summary: str = "") -> tuple[str, int]:
    details = generate_answer_details(question, history, user_id, summary)
    return details["answer"], details["total_tokens"]


# ---------- Tools for the agent ----------

SMALL_TALK_REPLIES = {
    "greeting": {
        "en": "Hi! What psychology topic would you like to explore?",
        "ar": "مرحباً! ما موضوع علم النفس الذي تود استكشافه؟",
    },
    "thanks": {
        "en": "You're welcome! Would you like to explore another topic?",
        "ar": "على الرحب والسعة! هل تود استكشاف موضوع آخر؟",
    },
    "how_are_you": {
        "en": "I'm doing well, thanks for asking! What psychology topic would you like to explore?",
        "ar": "أنا بخير، شكراً لسؤالك! ما موضوع علم النفس الذي تود استكشافه؟",
    },
    "about_tutor": {
        "en": "I'm a psychology tutor. I can explain concepts, theories, and research in English or Arabic. What would you like to learn about?",
        "ar": "أنا معلم لعلم النفس. أستطيع شرح المفاهيم والنظريات والأبحاث بالإنجليزية أو العربية. ما الذي تود تعلمه؟",
    },
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "small_talk_reply",
            "description": (
                "Use for greetings, thanks, 'how are you', or questions about what you can do. "
                "Works in English or Arabic. Decide by meaning, not by exact words. "
                "Returns the reply to send to the learner."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(SMALL_TALK_REPLIES.keys())},
                    "language": {"type": "string", "enum": ["en", "ar"]},
                },
                "required": ["kind", "language"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_glossary",
            "description": "Get the Arabic rendering of an English psychology term from the glossary.",
            "parameters": {
                "type": "object",
                "properties": {"term": {"type": "string"}},
                "required": ["term"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_past_questions",
            "description": "List the learner's earlier questions across all their conversations, oldest first.",
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "define_term",
            "description": (
                "Get the vetted English definition of a psychology term. "
                "Use it before defining a term yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {"term": {"type": "string"}},
                "required": ["term"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "make_quiz",
            "description": (
                "Get a multiple-choice practice question on a topic. Returns the question, "
                "the options, and the answer, which must stay hidden until the learner answers."
            ),
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string"}},
                "required": ["topic"],
            },
        },
    },
]


def run_tool(name: str, args: dict, user_id: int) -> str:
    if name == "small_talk_reply":
        kind = str(args.get("kind", ""))
        language = "ar" if args.get("language") == "ar" else "en"
        reply = SMALL_TALK_REPLIES.get(kind)
        if reply is None:
            return json.dumps({"error": f"Unknown kind: {kind}"})
        return reply[language]

    if name == "lookup_glossary":
        term = str(args.get("term", "")).strip().lower()
        arabic = next((ar for en, ar in glossary.items() if en.lower() == term), None)
        return json.dumps({"term": term, "arabic": arabic})

    if name == "list_past_questions":
        limit = min(max(int(args.get("limit", 10)), 1), 20)
        with DBSession(engine) as db:
            rows = (
                db.query(Message.content)
                .join(Conversation, Conversation.id == Message.conversation_id)
                .filter(Conversation.user_id == user_id, Message.role == "user")  # only this learner's data
                .order_by(Message.id.desc())
                .limit(limit)
                .all()
            )
        return json.dumps({"questions": [r[0][:300] for r in reversed(rows)]})

    if name == "define_term":
        term = str(args.get("term", "")).strip().lower()
        entry = next((v for k, v in definitions.items() if k.lower() == term), None)
        if entry is None:
            return json.dumps({
                "term": term,
                "found": False,
                "note": "Not in the vetted list. Explain it yourself and say it is not from the vetted list.",
            })
        return json.dumps({"term": term, "found": True, **entry})

    if name == "make_quiz":
        topic = str(args.get("topic", "")).strip().lower()
        matches = [q for q in quizzes if topic and topic in q["topic"].lower()]
        if not matches:
            return json.dumps({"found": False, "note": "No practice questions for this topic yet."})
        q = random.choice(matches)
        return json.dumps({
            "found": True,
            "question": q["question"],
            "options": q["options"],
            "answer_index": q["answer_index"],
            "explanation": q["explanation"],
        })

    return json.dumps({"error": f"Unknown tool: {name}"})


GREETING_PATTERNS = {
    "greeting": {"hi", "hello", "hey", "good morning", "good evening", "مرحبا", "اهلا", "أهلا", "السلام عليكم"},
    "thanks": {"thanks", "thank you", "thx", "شكرا"},
    "how_are_you": {"how are you", "how are you doing", "how r u", "كيف حالك", "كيفك"},
}


def quick_small_talk(message: str) -> Optional[str]:
    # Only a short message that is exactly a greeting gets a canned reply, so questions are never caught here.
    text = re.sub(r"[^\w\s]", "", message).strip().lower()
    if len(text) > 40:
        return None
    kind = next((k for k, phrases in GREETING_PATTERNS.items() if text in phrases), None)
    if kind is None:
        return None
    language = "ar" if re.search(r"[\u0600-\u06FF]", message) else "en"
    return SMALL_TALK_REPLIES[kind][language]


def run_agent(message: str, history: List[Turn], user_id: int, summary: str = "") -> dict:
    """Let the model answer directly or call tools, up to MAX_AGENT_STEPS model calls."""
    canned = quick_small_talk(message)
    if canned is not None:
        # A plain greeting needs no model call, so it costs no tokens.
        return {"answer": canned, "tokens": 0, "truncated": False}
    messages = [{"role": "system", "content": build_system_prompt(summary, message, history)}]
    messages += [{"role": t.role, "content": t.content[:MAX_QUESTION_CHARS]} for t in history]
    messages.append({"role": "user", "content": message})
    total_tokens = 0

    for _ in range(MAX_AGENT_STEPS):
        # Stop before another model call if the learner has used up today's tokens.
        if tokens_used_today(user_id) >= TOKEN_LIMIT_PER_DAY:
            return {
                "answer": "You've used today's token limit. Please try again tomorrow.",
                "tokens": total_tokens,
                "truncated": False,
            }

        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=1500,
            messages=messages,
            tools=TOOLS,
        )
        record_usage(user_id, response)
        usage = getattr(response, "usage", None)
        total_tokens += int(getattr(usage, "total_tokens", 0) or 0) if usage else 0

        choice = response.choices[0]
        msg = choice.message
        if not msg.tool_calls:
            return {
                "answer": msg.content or "",
                "tokens": total_tokens,
                "truncated": choice.finish_reason == "length",
            }

        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = run_tool(call.function.name, args, user_id)

            # A small-talk reply is already final text, so return it without another model call.
            if call.function.name == "small_talk_reply" and not result.startswith("{"):
                return {"answer": result, "tokens": total_tokens, "truncated": False}

            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return {
        "answer": "I couldn't finish answering that. Could you ask a narrower question?",
        "tokens": total_tokens,
        "truncated": False,
    }


# ---------- Accounts ----------

@app.post("/register")
def register(creds: Credentials, request: Request):
    with DBSession(engine) as db:
        user = User(email=creds.email, password_hash=hash_password(creds.password))
        db.add(user)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            return JSONResponse(
                status_code=409,
                content={"error": "An account with this email already exists."},
            )
        db.refresh(user)
        email, user_id = user.email, user.id
    request.session["user_id"] = user_id
    return {"email": email}


@app.post("/login")
def login(creds: Credentials, request: Request):
    ip = request.client.host if request.client else "unknown"
    cutoff = utc_now() - LOGIN_WINDOW
    with DBSession(engine) as db:
        # Clean up attempts that are outside the window, so the table doesn't grow forever.
        db.query(LoginAttempt).filter(LoginAttempt.attempted_at < cutoff).delete()
        db.commit()

        email_failures = (
            db.query(LoginAttempt)
            .filter(LoginAttempt.email == creds.email, LoginAttempt.attempted_at >= cutoff)
            .count()
        )
        ip_failures = (
            db.query(LoginAttempt)
            .filter(LoginAttempt.ip == ip, LoginAttempt.attempted_at >= cutoff)
            .count()
        )
        if email_failures >= LOGIN_MAX_FAILURES or ip_failures >= LOGIN_MAX_FAILURES_PER_IP:
            return JSONResponse(
                status_code=429,
                content={"error": "Too many failed attempts. Try again in 15 minutes."},
            )

        user = db.query(User).filter(User.email == creds.email).first()
        if user is None or not verify_password(creds.password, user.password_hash):
            # Record failures even for unknown emails so guessing can't reveal which accounts exist.
            db.add(LoginAttempt(email=creds.email, ip=ip))
            db.commit()
            return JSONResponse(
                status_code=401,
                content={"error": "Incorrect email or password."},
            )
        email, user_id = user.email, user.id
    request.session["user_id"] = user_id
    return {"email": email}


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    return {"ok": True}


@app.get("/me")
def me(request: Request):
    user_id = request.session.get("user_id")
    if user_id is None:
        return JSONResponse(status_code=401, content={"error": "Not logged in."})
    with DBSession(engine) as db:
        user = db.get(User, user_id)
        if user is None:
            request.session.clear()
            return JSONResponse(status_code=401, content={"error": "Not logged in."})
        email = user.email
    return {
        "email": email,
        "tokens_used": tokens_used_today(user_id),
        "token_limit": TOKEN_LIMIT_PER_DAY,
        "resets_at": reset_timestamp(),
    }


# ---------- Saved conversations (login required) ----------

@app.get("/api/conversation/current")
def current_conversation(user_id: int = Depends(current_user_id)):
    with DBSession(engine) as db:
        conversation = (
            db.query(Conversation)
            .filter(Conversation.user_id == user_id)
            .order_by(Conversation.id.desc())
            .first()
        )
        if conversation is None:
            return {"conversation_id": None, "messages": []}
        rows = (
            db.query(Message)
            .filter(Message.conversation_id == conversation.id)
            .order_by(Message.id)
            .all()
        )
        return {
            "conversation_id": conversation.id,
            "messages": [{"role": m.role, "content": m.content, "tokens": m.tokens} for m in rows],
        }


def conversation_title(db: DBSession, conversation_id: int) -> str:
    first = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id, Message.role == "user")
        .order_by(Message.id)
        .first()
    )
    if first is None:
        return "New conversation"
    text = " ".join(first.content.split())
    return text[:60] + ("..." if len(text) > 60 else "")


@app.get("/api/conversations")
def list_conversations(user_id: int = Depends(current_user_id)):
    with DBSession(engine) as db:
        conversations = (
            db.query(Conversation)
            .filter(Conversation.user_id == user_id)
            .order_by(Conversation.id.desc())
            .limit(50)
            .all()
        )
        items = []
        for conversation in conversations:
            has_messages = (
                db.query(Message.id)
                .filter(Message.conversation_id == conversation.id)
                .first()
            )
            if has_messages is None:
                continue
            items.append({"id": conversation.id, "title": conversation_title(db, conversation.id)})
    return {"conversations": items}


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: int, user_id: int = Depends(current_user_id)):
    with DBSession(engine) as db:
        conversation = db.get(Conversation, conversation_id)
        if conversation is None or conversation.user_id != user_id:
            return JSONResponse(status_code=404, content={"error": "Conversation not found."})
        rows = (
            db.query(Message)
            .filter(Message.conversation_id == conversation.id)
            .order_by(Message.id)
            .all()
        )
        return {
            "conversation_id": conversation.id,
            "messages": [{"role": m.role, "content": m.content, "tokens": m.tokens} for m in rows],
        }


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: int, user_id: int = Depends(current_user_id)):
    with DBSession(engine) as db:
        conversation = db.get(Conversation, conversation_id)
        if conversation is None or conversation.user_id != user_id:
            return JSONResponse(status_code=404, content={"error": "Conversation not found."})
        db.query(Message).filter(Message.conversation_id == conversation.id).delete()
        db.delete(conversation)
        db.commit()
    return {"ok": True}


# ---------- Tutor (login required) ----------

@app.post("/ask")
def ask(req: AskRequest, user_id: int = Depends(current_user_id)):
    blocked = token_limit_response(user_id)
    if blocked:
        return blocked
    question = req.question.strip()
    if not question:
        return {"answer": ""}
    if len(question) > MAX_QUESTION_CHARS:
        return {"answer": "Please keep your question shorter."}

    recent_history = req.history[-MAX_HISTORY_MESSAGES:]
    answer, _ = generate_answer(question, recent_history, user_id, req.summary)
    return {"answer": answer}


@app.post("/api/chat")
def api_chat(req: ChatRequest, background_tasks: BackgroundTasks,
             user_id: int = Depends(current_user_id)):
    message = req.message.strip()
    if not message:
        return JSONResponse(status_code=422, content={"error": "Please enter a question."})
    if len(message) > MAX_QUESTION_CHARS:
        return JSONResponse(
            status_code=422,
            content={"error": f"Please keep your question under {MAX_QUESTION_CHARS} characters."},
        )
    blocked = token_limit_response(user_id)
    if blocked:
        return blocked

    # Read the conversation and its history first. Keep the database work short
    # so it isn't open while the model is being called.
    conversation_id = None
    if req.conversation_id is not None:
        with DBSession(engine) as db:
            conversation = db.get(Conversation, req.conversation_id)
            if conversation is None or conversation.user_id != user_id:
                return JSONResponse(status_code=404, content={"error": "Conversation not found."})
            conversation_id = conversation.id

    try:
        summary, history = (
            load_context(conversation_id, user_id) if conversation_id is not None else ("", [])
        )
        result = run_agent(message, history, user_id, summary)
    except Exception:
        logger.exception("OpenRouter chat request failed")
        return JSONResponse(
            status_code=502,
            content={"error": "The AI service request failed. Check the server configuration and logs."},
        )

    reply = result["answer"]
    reply_tokens = result["tokens"]
    truncated = result["truncated"]

    # Save both sides only after a successful reply, so a failed request leaves no partial record.
    with DBSession(engine) as db:
        if conversation_id is None:
            conversation = Conversation(user_id=user_id)
            db.add(conversation)
            db.flush()  # assigns conversation.id
            conversation_id = conversation.id
        db.add_all([
            Message(conversation_id=conversation_id, role="user", content=message),
            Message(conversation_id=conversation_id, role="assistant", content=reply, tokens=reply_tokens),
        ])
        db.commit()

    # Fold older messages into the summary after the reply has been sent.
    background_tasks.add_task(fold_summary, conversation_id, user_id)

    return {
        "reply": reply,
        "conversation_id": conversation_id,
        "tokens": reply_tokens,
        "truncated": truncated,
    }


@app.post("/summarize")
def summarize(req: SummarizeRequest, user_id: int = Depends(current_user_id)):
    blocked = token_limit_response(user_id)
    if blocked:
        return blocked
    transcript = "\n".join(
        f"{'Learner' if t.role == 'user' else 'Tutor'}: {t.content[:MAX_QUESTION_CHARS]}"
        for t in req.messages
    )
    prompt = (
        "You maintain a running summary of a psychology tutoring conversation.\n\n"
        f"Current summary:\n{req.summary.strip() or '(none yet)'}\n\n"
        f"New messages to fold in:\n{transcript}\n\n"
        f"Write an updated summary under {MAX_SUMMARY_WORDS} words. Keep the topics "
        "covered, the key terms with their Arabic renderings, the examples used, and "
        "anything the learner asked for or is still working on. Output only the summary."
    )
    response = client.chat.completions.create(
        model=SUMMARY_MODEL,
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )
    record_usage(user_id, response)
    return {"summary": (response.choices[0].message.content or "").strip()}


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")
