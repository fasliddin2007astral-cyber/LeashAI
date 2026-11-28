import asyncio
import base64
from collections import deque
import hashlib
import hmac
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qsl

try:
    import msvcrt
except ImportError:  # pragma: no cover
    msvcrt = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("leashai.main")

from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from db_service import (
    append_user_memory,
    delete_chat_session,
    delete_generated_image,
    get_chat_session,
    get_daily_usage,
    get_generated_image,
    get_user_profile,
    increment_daily_usage,
    init_db,
    list_chat_sessions,
    list_generated_images,
    list_user_prompt_history,
    save_chat_session,
    save_generated_image,
    update_user_profile,
    upsert_user,
)
from media_service import (
    GENERATED_IMAGES_DIR,
    MediaServiceError,
    generate_image,
    generate_video,
)

load_dotenv()

BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("BOT_TOKEN") or "").strip()
DEFAULT_LOCAL_WEBAPP_URL = f"http://127.0.0.1:{os.getenv('PORT', '8005')}"
WEBAPP_URL = (os.getenv("WEBAPP_URL") or os.getenv("MINI_APP_URL") or DEFAULT_LOCAL_WEBAPP_URL).strip()
DAILY_GENERATION_LIMIT = int(os.getenv("DAILY_GENERATION_LIMIT", "20") or 0)
_bot_sessions: dict[int, dict] = {}


def verify_telegram_init_data(init_data: str) -> dict | None:
    """Verify Telegram WebApp initData HMAC-SHA256 signature and return user dict."""
    if not init_data or not BOT_TOKEN:
        return None
    pairs = parse_qsl(init_data, keep_blank_values=True)
    data_map = dict(pairs)
    received_hash = data_map.pop("hash", "")
    if not received_hash:
        return None

    data_check_string = "\n".join(f"{k}={v}" for k, v in sorted(data_map.items()))
    secret_key = hmac.new(b"WebAppData", BOT_TOKEN.encode("utf-8"), hashlib.sha256).digest()
    computed_hash = hmac.new(secret_key, data_check_string.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(computed_hash, received_hash):
        return None

    try:
        user_obj = json.loads(data_map.get("user") or "{}")
        return user_obj if isinstance(user_obj, dict) and user_obj.get("id") else None
    except json.JSONDecodeError:
        return None


def resolve_telegram_user_id(init_data: str | None, fallback_user_id: int | None) -> int | None:
    """Extract verified Telegram user_id from initData, or fallback when outside Mini App."""
    clean_init = (init_data or "").strip()
    if clean_init:
        user = verify_telegram_init_data(clean_init)
        if not user:
            raise HTTPException(status_code=401, detail="Telegram initData tekshiruvi muvaffaqiyatsiz tugadi")
        return int(user["id"])
    if fallback_user_id and int(fallback_user_id) > 0:
        return int(fallback_user_id)
    return None


def resolve_user_identity(
    request: Request,
    init_data: str | None = None,
    telegram_user_id: int | None = None,
    user_token: str | None = None,
) -> tuple[str, int | None]:
    """Resolve strict user_key ('tg:<id>' or 'web:<token>') and optional Telegram user_id."""
    raw_init = (init_data or request.headers.get("X-Telegram-Init-Data") or "").strip()
    if raw_init:
        tg_user = verify_telegram_init_data(raw_init)
        if not tg_user:
            raise HTTPException(status_code=401, detail="Telegram initData tekshiruvi muvaffaqiyatsiz tugadi")
        tg_uid = int(tg_user["id"])
        user_key = f"tg:{tg_uid}"
        upsert_user(
            user_key,
            telegram_user_id=tg_uid,
            username=tg_user.get("username"),
            first_name=tg_user.get("first_name"),
        )
        return user_key, tg_uid

    header_uid = request.headers.get("X-Telegram-User-Id")
    resolved_uid = telegram_user_id or (int(header_uid) if header_uid and header_uid.isdigit() else None)
    if resolved_uid and int(resolved_uid) > 0:
        tg_uid = int(resolved_uid)
        user_key = f"tg:{tg_uid}"
        upsert_user(user_key, telegram_user_id=tg_uid)
        return user_key, tg_uid

    raw_token = (user_token or request.headers.get("X-User-Token") or "").strip()
    if raw_token and re.fullmatch(r"[A-Za-z0-9_-]{8,64}", raw_token):
        user_key = f"web:{raw_token}"
        upsert_user(user_key)
        return user_key, None

    raise HTTPException(status_code=401, detail="Foydalanuvchi identifikatori topilmadi")


def _normalize_user_fact(fact: str) -> str:
    """Ensure stored/injected facts are clearly attributed to the user, never the AI."""
    clean = (fact or "").strip().lstrip("-• ").strip()
    if not clean:
        return ""
    if re.match(r"^(?:men|mening|i|my|я|мой|моя)\b", clean, re.I):
        return f"Foydalanuvchi haqida: {clean}"
    return clean


def build_user_memory_prompt(user_key: str | None) -> str:
    """Build a concise, role-separated system context block for the user's persistent memory."""
    if not user_key:
        return ""
    profile = get_user_profile(user_key)
    if not profile:
        return ""

    name = (profile.get("display_name") or profile.get("first_name") or "").strip()
    username = (profile.get("username") or "").strip()
    raw_notes = (profile.get("memory_notes") or "").strip()
    if not name and not username and not raw_notes:
        return ""

    normalized_lines = []
    for line in raw_notes.splitlines():
        norm = _normalize_user_fact(line)
        if norm:
            normalized_lines.append(f"- {norm}")

    lines = [
        "[Foydalanuvchi haqida ma'lumotlar — BULAR SENING (AI) EMAS, FOYDALANUVCHINING FAKTLARI]",
        f"- Foydalanuvchining ismi: {name or 'Hali aytilmagan'}",
    ]
    if username:
        lines.append(f"- Foydalanuvchi username: @{username}")
    if normalized_lines:
        lines.append("- Foydalanuvchi haqida saqlangan faktlar va afzalliklar:")
        lines.extend(normalized_lines)
    lines.append(
        "MUHIM QOIDA: Bu ma'lumotlar FOYDALANUVCHIGA tegishli. Sen (LeashAI assistent) hech qachon "
        "o'zingni foydalanuvchi o'rniga qo'yib 'Men Fasliddinman' yoki 'Men FDTUda o'qiyman' dema. "
        "Foydalanuvchi o'z ismi, o'qish joyi, kasbi yoki o'zi haqida so'rasa ('ismim nima?', 'qayerda o'qiyman?', "
        "'kasbim nima?', 'men haqimda nimalarni bilasan?'), foydalanuvchi haqidagi ma'lumotlarni 'Siz' / 'Sen' "
        "shaxsida (masalan: 'Sizning ismingiz ...', 'Siz ...') aniq eslatib javob ber."
    )
    return "\n".join(lines)


_QUESTION_RE = re.compile(
    r"(?:\?|\b(?:nima|nimani|nimalarni|nimalar|nimaman|kim|kimman|qayerda|qayerdan|qayerga|qachon|"
    r"qanday|qanaqa|qaysi|necha|nechta|qancha|nega|bormi|bilasanmi|bilasan|aytchi|eslaysanmi|"
    r"what|who|where|when|how|which|why|do you|can you|tell me|какой|какая|кто|что|где|когда|почему|как)\b)",
    re.I,
)
_COMMAND_RE = re.compile(
    r"^(?:rasm\s+(?:chiz|yarat)|video\s+yarat|tarjima\s+qil|kod\s+yoz|yozib\s+ber|"
    r"chizib\s+ber|tushuntirib\s+ber|draw\s+|generate\s+|translate\s+)",
    re.I,
)
_GREETING_RE = re.compile(
    r"^(?:salom|assalomu\s+alaykum|va\s+alaykum\s+assalom|qalesan|qalaysiz|yaxshimisiz|"
    r"hello|hi|hey|good\s+(?:morning|afternoon|evening)|привет|здравствуйте)[!.,\s]*$",
    re.I,
)


def _is_non_memory_sentence(sentence: str) -> bool:
    """Return True for questions, commands, or greetings that must never be saved to memory."""
    s = (sentence or "").strip()
    if not s or s.startswith("/"):
        return True
    if _GREETING_RE.match(s) or _COMMAND_RE.match(s) or _QUESTION_RE.search(s):
        return True
    # Uzbek -mi interrogative endings (e.g. 'bilasanmi', 'ismimmi'), without blocking '-chi' professions like 'dasturchi'
    if re.search(r"\b\w+mi[.!]*$", s, re.I) and not re.search(r"\b(ismi|kasbi|yoshi)\b", s, re.I):
        return True
    return False


def extract_user_memory_fallback(text: str) -> tuple[str | None, list[str]]:
    """Rule-based Uzbek/English extractor for declarative user facts and preferences only."""
    clean = (text or "").strip()
    if not clean or clean.startswith("/"):
        return None, []

    name: str | None = None
    facts: list[str] = []

    name_patterns = [
        r"(?:mening\s+ismim|ismim)\s+([A-Za-zА-Яа-яЎўҚқҒғҲҳO'o'G'g'ʼ']{2,30})",
        r"(?:my\s+name\s+is|call\s+me)\s+([A-Za-z]{2,30})",
        r"meni\s+([A-Za-zА-Яа-яЎўҚқҒғҲҳO'o'G'g'ʼ']{2,30})\s+deb\s+(?:chaqir|ata)",
    ]
    cue_patterns = [
        r"(?:yaxshi\s+ko['‘’`]?raman|yoqtiraman|qiziqaman|afzal\s+ko['‘’`]?raman)",
        r"(?:kasbim\s+\w+|mening\s+kasbim|ishlayman|o['‘’`]?qiyman|yoshim\s+\d+|yashayman|dasturchiman|talabaman)",
        r"(?:tilida\s+javob\s+ber|qisqa\s+javob\s+ber|batafsil\s+javob\s+ber)",
        r"(?:\bi\s+like\b|\bi\s+love\b|\bi\s+prefer\b|\bi\s+work\s+as\b|\bi\s+am\s+a\b)",
    ]

    for sentence in re.split(r"(?<=[.!?\n])\s+|\n+", clean):
        sent = sentence.strip()
        if _is_non_memory_sentence(sent):
            continue

        if not name:
            for pat in name_patterns:
                m = re.search(pat, sent, re.I)
                if m:
                    candidate = m.group(1).strip(".,!?\"' ")
                    if candidate.lower() not in {"nima", "kim", "what", "who", "deb", "qanday"}:
                        name = candidate[0].upper() + candidate[1:]
                        break

        if any(re.search(pat, sent, re.I) for pat in cue_patterns):
            facts.append(_normalize_user_fact(sent[:220]))

    return name, facts


async def _extract_memory_with_llm(user_key: str, text: str) -> None:
    """Best-effort async LLM fact extraction for richer memory notes."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key or len(text) < 8:
        return
    prompt = (
        "Extract ONLY explicit persistent personal facts the user stated about themselves (name, profession, "
        "interests, preferred answer style/language). NEVER extract questions, greetings, or commands. "
        'Return ONLY JSON: {"name": string|null, "facts": [string, ...]}. If none, return {"name": null, "facts": []}.\n\n'
        f"Message: {text[:400]}"
    )
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(
                OPENROUTER_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "google/gemma-4-26b-a4b-it:free",
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
            )
        if resp.status_code != 200:
            return
        raw = (resp.json().get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return
        parsed = json.loads(m.group(0))
        llm_name = parsed.get("name") if isinstance(parsed.get("name"), str) else None
        llm_facts = [
            str(f).strip()
            for f in (parsed.get("facts") or [])
            if isinstance(f, str) and f.strip() and not _is_non_memory_sentence(f)
        ]
        if llm_name or llm_facts:
            append_user_memory(user_key, new_display_name=llm_name, new_facts=llm_facts[:3])
    except Exception:
        pass


def record_user_memory_from_message(user_key: str | None, text: str) -> None:
    """Synchronously save rule-based memory and schedule optional LLM extraction."""
    if not user_key or not text or text.strip().startswith("/"):
        return

    name, facts = extract_user_memory_fallback(text)
    if name or facts:
        append_user_memory(user_key, new_display_name=name, new_facts=facts)

    declarative_parts = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+|\n+", text) if not _is_non_memory_sentence(s)]
    if declarative_parts and any(
        re.search(p, " ".join(declarative_parts), re.I)
        for p in (r"ismim|yoqtir|qiziq|afzal|kasbim|ishlayman|o['‘’`]?qiyman|yoshim|yashayman|tilida|uslub|my\s+name|i\s+like|prefer", )
    ):
        try:
            asyncio.get_running_loop().create_task(_extract_memory_with_llm(user_key, " ".join(declarative_parts)))
        except RuntimeError:
            pass

BOT_MODELS = [
    ("auto", "Avto (Aqlli tanlov)"),
    ("google/gemma-4-31b-it:free", "Gemma 4 31B (free)"),
    ("google/gemma-4-26b-a4b-it:free", "Gemma 4 26B A4B (free)"),
    ("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "Nemotron 3 Nano Omni (free)"),
]


def get_bot_session(user_id: int) -> dict:
    if user_id not in _bot_sessions:
        _bot_sessions[user_id] = {"model": "auto", "history": []}
    return _bot_sessions[user_id]


def resolve_bot_model(selected: str, text: str, has_image: bool = False) -> str:
    if selected and selected != "auto":
        return selected
    if has_image:
        return "google/gemma-4-31b-it:free"
    if re.search(r"```|\b(function|const|def|import|class|SELECT|API|python|javascript|kod|xato|dastur)\b", text, re.I):
        return "google/gemma-4-31b-it:free"
    if len(text) > 300 or re.search(r"\b(tahlil|xulosa|summarize|analyze)\b", text, re.I):
        return "google/gemma-4-26b-a4b-it:free"
    return "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"


async def tg_api(client: httpx.AsyncClient, method: str, payload: dict) -> dict:
    if not BOT_TOKEN:
        return {}
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/{method}"
    resp = await client.post(url, json=payload, timeout=35.0)
    return resp.json()


async def prepare_image_bytes(client: httpx.AsyncClient, image_source: str) -> tuple[str, bytes, str]:
    """Load real image bytes from local disk, data URI, or remote URL for multipart upload."""
    if os.path.isfile(image_source):
        ext = Path(image_source).suffix.lower()
        mime = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(ext, "image/jpeg")
        with open(image_source, "rb") as fh:
            return Path(image_source).name, fh.read(), mime

    if image_source.startswith("data:image/"):
        header, b64_data = image_source.split(",", 1)
        mime = header.split(";")[0].replace("data:", "") or "image/png"
        ext = mime.split("/")[-1].replace("jpeg", "jpg")
        return f"leashai_image.{ext}", base64.b64decode(b64_data), mime

    if image_source.startswith("http://") or image_source.startswith("https://"):
        resp = await client.get(image_source, follow_redirects=True, timeout=30.0)
        if resp.status_code != 200 or not resp.content:
            raise ValueError(f"Rasmni URL dan yuklab bo'lmadi (HTTP {resp.status_code})")
        ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
        mime = ctype if ctype.startswith("image/") else "image/jpeg"
        ext = {"image/png": "png", "image/webp": "webp", "image/gif": "gif"}.get(mime, "jpg")
        return f"leashai_image.{ext}", resp.content, mime

    raise ValueError("Rasm fayli topilmadi")


async def send_tg_photo(client: httpx.AsyncClient, chat_id: int, image_source: str, caption: str = "") -> None:
    if not BOT_TOKEN:
        return
    filename, raw_bytes, mime = await prepare_image_bytes(client, image_source)
    photo_url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    resp = await client.post(
        photo_url,
        data={"chat_id": str(chat_id), "caption": caption[:1024]},
        files={"photo": (filename, raw_bytes, mime)},
        timeout=45.0,
    )
    ok = resp.status_code == 200 and resp.json().get("ok") is True
    if not ok:
        doc_url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendDocument"
        doc_resp = await client.post(
            doc_url,
            data={"chat_id": str(chat_id), "caption": caption[:1024]},
            files={"document": (filename, raw_bytes, mime)},
            timeout=45.0,
        )
        if doc_resp.status_code != 200 or doc_resp.json().get("ok") is not True:
            raise RuntimeError(f"Telegram API xatosi: {doc_resp.text[:160]}")


async def send_tg_chunks(client: httpx.AsyncClient, chat_id: int, text: str) -> None:
    text = text.strip() or "Bo‘sh javob qaytdi."
    for i in range(0, len(text), 4000):
        await tg_api(client, "sendMessage", {"chat_id": chat_id, "text": text[i : i + 4000]})


async def ask_openrouter_once(client: httpx.AsyncClient, model: str, messages: list[dict]) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return "OPENROUTER_API_KEY .env faylida sozlanmagan."
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": model, "messages": messages, "stream": False}
    resp = await client.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60.0)
    if resp.status_code != 200:
        return format_openrouter_error(resp.status_code, resp.content)
    data = resp.json()
    return (
        data.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "")
        .strip()
    ) or "Javob olinmadi."


async def handle_bot_update(client: httpx.AsyncClient, update: dict) -> None:
    if "callback_query" in update:
        cq = update["callback_query"]
        cq_id = cq.get("id")
        data = cq.get("data", "")
        user_id = cq.get("from", {}).get("id")
        msg = cq.get("message", {})
        chat_id = msg.get("chat", {}).get("id")
        message_id = msg.get("message_id")
        if data.startswith("model:") and user_id and chat_id:
            chosen = data.split("model:", 1)[1]
            session = get_bot_session(user_id)
            session["model"] = chosen
            label = dict(BOT_MODELS).get(chosen, chosen)
            await tg_api(client, "answerCallbackQuery", {"callback_query_id": cq_id, "text": f"Tanlandi: {label}"})
            if message_id:
                await tg_api(
                    client,
                    "editMessageText",
                    {
                        "chat_id": chat_id,
                        "message_id": message_id,
                        "text": f"✦ Faol model: {label}",
                    },
                )
        return

    msg = update.get("message")
    if not msg:
        return

    chat_id = msg.get("chat", {}).get("id")
    user_id = msg.get("from", {}).get("id") or chat_id
    if not chat_id:
        return

    session = get_bot_session(user_id)
    text = (msg.get("text") or "").strip()

    if text.startswith("/start"):
        app_url = (os.getenv("WEBAPP_URL") or os.getenv("MINI_APP_URL") or WEBAPP_URL).strip()
        welcome = (
            "✦ LeashAI ga xush kelibsiz!\n\n"
            "Mini App’ni ochishingiz yoki shu chatning o‘zida savol (yoki rasm) yuborishingiz mumkin.\n\n"
            "Buyruqlar:\n"
            "/image <matn> — Rasm yaratish\n"
            "/video <matn> — Video yaratish\n"
            "/new — Yangi suhbat\n"
            "/model — Modelni tanlash"
        )
        payload: dict = {"chat_id": chat_id, "text": welcome}
        if app_url.startswith("https://"):
            payload["reply_markup"] = {
                "inline_keyboard": [[{"text": "🚀 LeashAI Mini App", "web_app": {"url": app_url}}]]
            }
        await tg_api(client, "sendMessage", payload)
        return

    if text.startswith("/image"):
        img_prompt = re.sub(r"^/image(?:@\w+)?\s*", "", text, count=1).strip()
        logger.info("[bot:/image] user_id=%s raw_prompt=%r clean_prompt=%r", user_id, text, img_prompt)
        if not img_prompt:
            await tg_api(
                client,
                "sendMessage",
                {"chat_id": chat_id, "text": "Foydalanish: /image <tavsif>\nMasalan: /image kosmosdagi mushuk"},
            )
            return
        await tg_api(client, "sendChatAction", {"chat_id": chat_id, "action": "upload_photo"})
        try:
            result = await generate_image(img_prompt)
            photo_src = result.get("file_path") or result["image_url"]
            await send_tg_photo(client, chat_id, photo_src, caption=f"🎨 {img_prompt}")
        except MediaServiceError as exc:
            logger.warning("[bot:/image] error=%s", exc.detail)
            await tg_api(client, "sendMessage", {"chat_id": chat_id, "text": f"Rasm xatosi: {exc.detail}"})
        return

    if text.startswith("/video"):
        vid_prompt = re.sub(r"^/video(?:@\w+)?\s*", "", text, count=1).strip()
        if not vid_prompt:
            await tg_api(
                client,
                "sendMessage",
                {"chat_id": chat_id, "text": "Foydalanish: /video <tavsif>\nMasalan: /video tog'lar ustida uchayotgan burgut"},
            )
            return
        await tg_api(client, "sendChatAction", {"chat_id": chat_id, "action": "upload_video"})
        try:
            result = await generate_video(vid_prompt)
            if result.get("video_url"):
                await tg_api(
                    client,
                    "sendVideo",
                    {"chat_id": chat_id, "video": result["video_url"], "caption": f"🎬 {vid_prompt}"[:1024]},
                )
            else:
                await tg_api(client, "sendMessage", {"chat_id": chat_id, "text": result.get("message", "Video tayyorlanmadi.")})
        except MediaServiceError as exc:
            await tg_api(client, "sendMessage", {"chat_id": chat_id, "text": f"Video xatosi: {exc.detail}"})
        return

    if text.startswith("/new"):
        session["history"] = []
        await tg_api(client, "sendMessage", {"chat_id": chat_id, "text": "✦ Yangi suhbat boshlandi. Savolingizni yozing!"})
        return

    if text.startswith("/model") or text.lower() == "model":
        keyboard = [
            [{"text": f"{'✓ ' if session['model'] == mid else ''}{label}", "callback_data": f"model:{mid}"}]
            for mid, label in BOT_MODELS
        ]
        await tg_api(
            client,
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": "Qaysi AI modeldan foydalanamiz?",
                "reply_markup": {"inline_keyboard": keyboard},
            },
        )
        return

    if msg.get("photo"):
        await tg_api(client, "sendChatAction", {"chat_id": chat_id, "action": "typing"})
        photo = msg["photo"][-1]
        file_info = await tg_api(client, "getFile", {"file_id": photo["file_id"]})
        file_path = file_info.get("result", {}).get("file_path")
        if not file_path:
            await tg_api(client, "sendMessage", {"chat_id": chat_id, "text": "Rasmni yuklab bo‘lmadi."})
            return

        file_resp = await client.get(f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}", timeout=30.0)
        b64 = base64.b64encode(file_resp.content).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64}"
        caption = (msg.get("caption") or "").strip() or "Ushbu rasmni batafsil tahlil qilib, o‘zbek tilida tushuntirib ber."
        model = resolve_bot_model(session["model"], caption, has_image=True)
        vision_msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": caption},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
        reply = await ask_openrouter_once(client, model, [*session["history"][-10:], vision_msg])
        session["history"].append({"role": "user", "content": f"[Rasm] {caption}"})
        session["history"].append({"role": "assistant", "content": reply})
        session["history"] = session["history"][-20:]
        await send_tg_chunks(client, chat_id, reply)
        return

    if text:
        tg_from = msg.get("from") or {}
        tg_user_key = f"tg:{user_id}"
        upsert_user(
            tg_user_key,
            telegram_user_id=user_id,
            username=tg_from.get("username"),
            first_name=tg_from.get("first_name"),
        )
        record_user_memory_from_message(tg_user_key, text)
        memory_prompt = build_user_memory_prompt(tg_user_key)

        await tg_api(client, "sendChatAction", {"chat_id": chat_id, "action": "typing"})
        session["history"].append({"role": "user", "content": text})
        session["history"] = session["history"][-20:]
        model = resolve_bot_model(session["model"], text, has_image=False)
        bot_messages = (
            [{"role": "system", "content": memory_prompt}, *session["history"]]
            if memory_prompt
            else session["history"]
        )
        reply = await ask_openrouter_once(client, model, bot_messages)
        session["history"].append({"role": "assistant", "content": reply})
        session["history"] = session["history"][-20:]
        await send_tg_chunks(client, chat_id, reply)


_seen_update_ids: deque[int] = deque(maxlen=200)
_bot_lock_file = None


def _acquire_bot_lock() -> bool:
    """Ensure only one uvicorn worker/instance runs Telegram getUpdates polling."""
    global _bot_lock_file
    lock_path = BASE_DIR / ".bot_polling.lock"
    try:
        fh = open(lock_path, "a+")
        if msvcrt is not None:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        _bot_lock_file = fh
        return True
    except OSError:
        try:
            fh.close()
        except Exception:
            pass
        return False


def _release_bot_lock() -> None:
    global _bot_lock_file
    if _bot_lock_file is not None:
        try:
            if msvcrt is not None:
                _bot_lock_file.seek(0)
                msvcrt.locking(_bot_lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            _bot_lock_file.close()
        except Exception:
            pass
        _bot_lock_file = None


async def telegram_bot_loop() -> None:
    if not BOT_TOKEN:
        return
    if not _acquire_bot_lock():
        logger.warning("[bot] Boshqa polling jarayoni allaqachon ishlamoqda; dublikat polling o‘chirildi.")
        return

    offset = 0
    try:
        async with httpx.AsyncClient(timeout=40.0) as client:
            await tg_api(client, "deleteWebhook", {"drop_pending_updates": False})
            logger.info("[bot] Polling boshlandi (single-instance lock faol)")
            while True:
                try:
                    res = await client.get(
                        f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates",
                        params={"offset": offset, "timeout": 25},
                        timeout=35.0,
                    )
                    if res.status_code == 409:
                        logger.warning("[bot] 409 Conflict — boshqa polling jarayoni bilan to‘qnashuv, 5s kutilmoqda")
                        await asyncio.sleep(5)
                        continue
                    data = res.json()
                    for upd in data.get("result", []):
                        upd_id = upd.get("update_id")
                        if isinstance(upd_id, int):
                            offset = max(offset, upd_id + 1)
                            if upd_id in _seen_update_ids:
                                continue
                            _seen_update_ids.append(upd_id)
                        try:
                            await handle_bot_update(client, upd)
                        except Exception as exc:
                            logger.warning("[bot] update error: %s", exc)
                            continue
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.warning("[bot] polling error: %s", exc)
                    await asyncio.sleep(3)
    finally:
        _release_bot_lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        init_db()
        logger.info("[startup] Database ready (backend=%s)", "external" if os.getenv("DATABASE_URL") else "sqlite")
    except Exception as exc:
        logger.error("[startup] Database initialization failed: %s", exc)
        raise
    bot_task = asyncio.create_task(telegram_bot_loop()) if BOT_TOKEN else None
    try:
        yield
    finally:
        if bot_task:
            bot_task.cancel()
            try:
                await bot_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="LeashAI", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def telegram_webview_headers(request: Request, call_next):
    response = await call_next(request)
    if "x-frame-options" in response.headers:
        del response.headers["x-frame-options"]
    response.headers["Content-Security-Policy"] = "frame-ancestors *"
    return response

BASE_DIR = Path(__file__).resolve().parent
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
MAX_MESSAGES = 20
MAX_MESSAGE_CHARS = 12000
MODELS_CACHE_TTL = 600

_models_cache: dict = {"ts": 0.0, "models": []}

PROVIDER_NAMES = {
    "google": "Google",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "meta-llama": "Meta",
    "deepseek": "DeepSeek",
    "qwen": "Qwen",
    "mistralai": "Mistral",
    "nvidia": "NVIDIA",
    "x-ai": "xAI",
    "cohere": "Cohere",
    "baidu": "Baidu",
    "openrouter": "OpenRouter",
    "liquid": "Liquid",
    "microsoft": "Microsoft",
    "perplexity": "Perplexity",
}


def normalize_provider(model_id: str) -> str:
    prefix = model_id.split("/", 1)[0].lower() if "/" in model_id else "other"
    return PROVIDER_NAMES.get(prefix, prefix.replace("-", " ").title())


def is_model_free(model_id: str, pricing: dict | None) -> bool:
    if model_id.endswith(":free") or model_id == "openrouter/free":
        return True
    if not isinstance(pricing, dict):
        return False
    try:
        prompt_cost = float(pricing.get("prompt", 1) or 0)
        comp_cost = float(pricing.get("completion", 1) or 0)
        return prompt_cost == 0 and comp_cost == 0
    except (TypeError, ValueError):
        return False


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str = "meta-llama/llama-3.3-70b-instruct:free"


class ImageRequest(BaseModel):
    prompt: str
    aspect_ratio: str | None = None
    style: str | None = None
    init_data: str | None = None
    telegram_user_id: int | None = None


class TelegramSendImageRequest(BaseModel):
    image_id: int | None = None
    image_url: str | None = None
    caption: str | None = None
    init_data: str | None = None
    telegram_user_id: int | None = None


class VideoRequest(BaseModel):
    prompt: str
    aspect_ratio: str | None = "16:9"
    duration: int | None = 5


class ChatSessionMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatSessionUpsertRequest(BaseModel):
    id: str | None = None
    title: str = "Yangi suhbat"
    messages: list[ChatSessionMessage] | None = None


class ProfileUpdateRequest(BaseModel):
    display_name: str | None = None
    memory_notes: str | None = None
    clear_memory: bool = False


def format_openrouter_error(status_code: int, body_bytes: bytes) -> str:
    if status_code == 429:
        return "Error (429): Model vaqtincha band, boshqa :free model tanlab ko‘ring."
    raw = body_bytes.decode("utf-8", errors="ignore").strip()
    try:
        parsed = json.loads(raw)
        detail = parsed.get("error", {}).get("message") or parsed.get("detail") or raw
    except (json.JSONDecodeError, AttributeError):
        detail = raw or "Noma'lum xatolik"
    return f"Error ({status_code}): {detail}"


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "bot_enabled": bool(BOT_TOKEN)}


@app.get("/api/media/images/{filename}")
async def serve_generated_image(filename: str):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", filename):
        raise HTTPException(status_code=400, detail="Noto‘g‘ri fayl nomi")
    file_path = GENERATED_IMAGES_DIR / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Rasm topilmadi")
    ext = file_path.suffix.lower()
    media_type = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(ext, "image/jpeg")
    return FileResponse(file_path, media_type=media_type)


@app.get("/api/usage")
async def api_get_usage(request: Request, init_data: str | None = None, telegram_user_id: int | None = None):
    tg_uid = resolve_telegram_user_id(
        init_data or request.headers.get("X-Telegram-Init-Data"),
        telegram_user_id,
    )
    return get_daily_usage(tg_uid, DAILY_GENERATION_LIMIT)


@app.post("/api/generate-image")
async def api_generate_image(req: ImageRequest, request: Request):
    user_key, tg_uid = resolve_user_identity(
        request,
        init_data=req.init_data,
        telegram_user_id=req.telegram_user_id,
    )
    usage = get_daily_usage(tg_uid, DAILY_GENERATION_LIMIT)
    if not usage["allowed"]:
        raise HTTPException(
            status_code=429,
            detail=f"Kunlik rasm yaratish limiti ({usage['limit']} ta) tugadi. Ertaga qayta urinib ko‘ring.",
        )

    logger.info(
        "[api:/api/generate-image] raw_prompt=%r aspect_ratio=%r style=%r user_key=%s",
        req.prompt,
        req.aspect_ratio,
        req.style,
        user_key,
    )
    try:
        result = await generate_image(req.prompt, aspect_ratio=req.aspect_ratio, style=req.style)
        saved = save_generated_image(
            {
                **result,
                "style": req.style,
                "aspect_ratio": req.aspect_ratio or "1:1",
                "telegram_user_id": tg_uid,
                "user_key": user_key,
            }
        )
        if tg_uid:
            increment_daily_usage(tg_uid)
        updated_usage = get_daily_usage(tg_uid, DAILY_GENERATION_LIMIT)
        return {
            **result,
            "id": saved["id"],
            "created_at": saved["created_at"],
            "daily_usage": updated_usage,
        }
    except MediaServiceError as exc:
        logger.warning("[api:/api/generate-image] error=%s", exc.detail)
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.post("/api/telegram/send-image")
async def api_telegram_send_image(req: TelegramSendImageRequest, request: Request):
    if not BOT_TOKEN:
        raise HTTPException(status_code=503, detail="TELEGRAM_BOT_TOKEN sozlanmagan")

    user_key, tg_uid = resolve_user_identity(
        request,
        init_data=req.init_data,
        telegram_user_id=req.telegram_user_id,
    )
    if not tg_uid:
        raise HTTPException(
            status_code=400,
            detail="Telegram foydalanuvchi ID si topilmadi. Mini App’ni Telegram bot ichidan oching.",
        )

    image_source = (req.image_url or "").strip()
    caption = (req.caption or "").strip() or "✦ LeashAI tomonidan yaratilgan rasm"

    if req.image_id:
        record = get_generated_image(req.image_id, user_key=user_key)
        if not record:
            raise HTTPException(status_code=404, detail="Rasm topilmadi")
        local_file = Path(record["file_path"])
        image_source = str(local_file) if local_file.is_file() else record["image_url"]
        if not req.caption and record.get("raw_prompt"):
            caption = f"✦ {record['raw_prompt']}"
    elif image_source.startswith("/api/media/images/"):
        filename = image_source.rsplit("/", 1)[-1]
        if re.fullmatch(r"[A-Za-z0-9_.-]+", filename):
            local_file = GENERATED_IMAGES_DIR / filename
            if local_file.is_file():
                image_source = str(local_file)

    if not image_source:
        raise HTTPException(status_code=400, detail="Yuborish uchun rasm manzili berilmadi")

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            await send_tg_photo(client, tg_uid, image_source, caption)
        return {"ok": True, "message": "Rasm Telegram botga yuborildi!"}
    except Exception as exc:
        logger.warning("[api:/api/telegram/send-image] error=%r", exc)
        raise HTTPException(status_code=502, detail="Rasmni Telegram botga yuborib bo‘lmadi") from exc


@app.get("/api/library")
async def api_get_library(request: Request, limit: int = 60, q: str | None = None):
    user_key, _ = resolve_user_identity(request)
    return {"items": list_generated_images(user_key=user_key, limit=limit, query=q)}


@app.delete("/api/library/{image_id}")
async def api_delete_library_item(image_id: int, request: Request):
    user_key, _ = resolve_user_identity(request)
    deleted = delete_generated_image(image_id, user_key=user_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="Rasm topilmadi")
    return {"deleted": True, "id": image_id}


@app.get("/api/prompt-history")
async def api_get_prompt_history(request: Request, limit: int = 8):
    user_key, _ = resolve_user_identity(request)
    return {"prompts": list_user_prompt_history(user_key=user_key, limit=limit)}


@app.get("/api/chats")
async def api_list_chats(request: Request, limit: int = 50):
    user_key, _ = resolve_user_identity(request)
    return {"chats": list_chat_sessions(user_key=user_key, limit=limit)}


@app.post("/api/chats")
async def api_create_chat(req: ChatSessionUpsertRequest, request: Request):
    user_key, _ = resolve_user_identity(request)
    chat_id = (req.id or "").strip() or f"chat_{int(time.time() * 1000)}_{os.urandom(3).hex()}"
    msgs = [m.model_dump() for m in req.messages] if req.messages is not None else None
    try:
        saved = save_chat_session(chat_id=chat_id, user_key=user_key, title=req.title, messages=msgs)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"chat": saved}


@app.get("/api/chats/{chat_id}")
async def api_get_chat(chat_id: str, request: Request):
    user_key, _ = resolve_user_identity(request)
    session = get_chat_session(chat_id=chat_id, user_key=user_key)
    if not session:
        raise HTTPException(status_code=404, detail="Chat topilmadi")
    return {"chat": session}


@app.put("/api/chats/{chat_id}")
async def api_update_chat(chat_id: str, req: ChatSessionUpsertRequest, request: Request):
    user_key, _ = resolve_user_identity(request)
    msgs = [m.model_dump() for m in req.messages] if req.messages is not None else None
    try:
        saved = save_chat_session(chat_id=chat_id, user_key=user_key, title=req.title, messages=msgs)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"chat": saved}


@app.delete("/api/chats/{chat_id}")
async def api_delete_chat(chat_id: str, request: Request):
    user_key, _ = resolve_user_identity(request)
    deleted = delete_chat_session(chat_id=chat_id, user_key=user_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat topilmadi")
    return {"deleted": True, "id": chat_id}


@app.get("/api/profile")
async def api_get_profile(request: Request):
    user_key, _ = resolve_user_identity(request)
    return {"profile": get_user_profile(user_key)}


@app.put("/api/profile")
async def api_update_profile(req: ProfileUpdateRequest, request: Request):
    user_key, _ = resolve_user_identity(request)
    updated = update_user_profile(
        user_key,
        display_name=req.display_name,
        memory_notes=req.memory_notes,
        clear_memory=req.clear_memory,
    )
    return {"profile": updated}


@app.delete("/api/profile/memory")
async def api_clear_profile_memory(request: Request):
    user_key, _ = resolve_user_identity(request)
    updated = update_user_profile(user_key, clear_memory=True)
    return {"profile": updated}


@app.post("/api/generate-video")
async def api_generate_video(req: VideoRequest):
    try:
        return await generate_video(req.prompt, aspect_ratio=req.aspect_ratio, duration=req.duration)
    except MediaServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/models")
async def list_models():
    now = time.time()
    if _models_cache["models"] and (now - _models_cache["ts"] < MODELS_CACHE_TTL):
        return {"models": _models_cache["models"], "source": "cache"}

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(OPENROUTER_MODELS_URL)
            resp.raise_for_status()
            payload = resp.json()

        raw_models = payload.get("data", [])
        parsed = []
        for m in raw_models:
            mid = str(m.get("id", "")).strip()
            if not mid:
                continue
            parsed.append({
                "id": mid,
                "name": str(m.get("name") or mid).strip(),
                "provider": normalize_provider(mid),
                "is_free": is_model_free(mid, m.get("pricing")),
            })

        if parsed:
            _models_cache["ts"] = now
            _models_cache["models"] = parsed
            return {"models": parsed, "source": "openrouter"}
    except Exception:
        if _models_cache["models"]:
            return {"models": _models_cache["models"], "source": "stale_cache"}

    return {"models": [], "source": "unavailable"}


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY is not configured in .env")

    model = req.model.strip()
    if not model:
        raise HTTPException(status_code=400, detail="Model tanlanmagan")

    if not req.messages:
        raise HTTPException(status_code=400, detail="Xabarlar ro‘yxati bo‘sh bo‘lishi mumkin emas")

    user_key: str | None = None
    try:
        user_key, _ = resolve_user_identity(request)
    except HTTPException as exc:
        if request.headers.get("X-Telegram-Init-Data"):
            raise exc

    messages = []
    for m in req.messages[-MAX_MESSAGES:]:
        content = m.content.strip()
        if not content:
            continue
        if len(content) > MAX_MESSAGE_CHARS:
            raise HTTPException(
                status_code=400,
                detail=f"Xabar uzunligi {MAX_MESSAGE_CHARS} belgidan oshmasligi kerak",
            )
        messages.append({"role": m.role, "content": content})

    if not messages:
        raise HTTPException(status_code=400, detail="Bo‘sh xabar yuborib bo‘lmaydi")

    last_user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    if user_key and last_user_msg:
        record_user_memory_from_message(user_key, last_user_msg)

    memory_prompt = build_user_memory_prompt(user_key)
    if memory_prompt:
        if messages[0]["role"] == "system":
            messages[0] = {"role": "system", "content": f"{messages[0]['content']}\n\n{memory_prompt}"}
        else:
            messages.insert(0, {"role": "system", "content": memory_prompt})

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
    }

    async def stream_response():
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", OPENROUTER_URL, headers=headers, json=payload) as resp:
                    if resp.status_code != 200:
                        error_bytes = await resp.aread()
                        yield format_openrouter_error(resp.status_code, error_bytes)
                        return

                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data = line[6:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            content = (
                                chunk.get("choices", [{}])[0]
                                .get("delta", {})
                                .get("content")
                            )
                            if content:
                                yield content
                        except (json.JSONDecodeError, IndexError, KeyError, TypeError):
                            continue
        except httpx.HTTPError as exc:
            yield f"\n[Connection error: {exc}]"

    return StreamingResponse(stream_response(), media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8005"))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
