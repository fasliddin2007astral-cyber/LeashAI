import base64
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import time
from typing import Any
from urllib.parse import quote
import uuid

import httpx

logger = logging.getLogger("leashai.media")
GENERATED_IMAGES_DIR = Path(__file__).resolve().parent / "generated_images"

POLLINATIONS_IMAGE_URL = "https://image.pollinations.ai/prompt"
POLLINATIONS_GEN_URL = "https://gen.pollinations.ai/image"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
PROMPT_TRANSLATE_MODELS = [
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
]

UZ_FALLBACK_WORDS: dict[str, str] = {
    "quyon": "a cute white rabbit",
    "қуён": "a cute white rabbit",
    "mushuk": "a cute cat",
    "мушук": "a cute cat",
    "qushcha": "a small cute bird",
    "қушча": "a small cute bird",
    "qush": "a beautiful bird in nature",
    "bug'u": "a deer",
    "bugu": "a deer",
    "буғу": "a deer",
    "maymun": "a monkey",
    "маймун": "a monkey",
    "sher": "a majestic lion in the savanna",
    "ayiq": "a brown bear in a forest",
    "bo'ri": "a gray wolf in misty mountains",
    "tulki": "a red fox in autumn forest",
    "baliq": "a colorful tropical fish underwater",
    "it": "a friendly dog portrait",
    "kuchuk": "a cute puppy",
    "кучук": "a cute puppy",
    "kuchukcha": "a cute little puppy",
    "ot": "a majestic horse running in a meadow",
    "gul": "a vibrant blooming flower",
    "tog": "a scenic mountain landscape at sunset",
    "tog'": "a scenic mountain landscape at sunset",
    "dengiz": "calm turquoise ocean waves",
    "mashina": "a sleek modern sports car",
    "uy": "a cozy modern house in nature",
    "kosmos": "colorful deep space nebula and stars",
}

UZ_WORD_MAP: dict[str, str] = {
    "bitta": "one",
    "ikkita": "two",
    "uchta": "three",
    "chiroyli": "beautiful",
    "katta": "big",
    "kichik": "small",
    "oq": "white",
    "qora": "black",
    "qizil": "red",
    "ko'k": "blue",
    "yashil": "green",
    "sariq": "yellow",
    "maymun": "monkey",
    "quyon": "rabbit",
    "mushuk": "cat",
    "qushcha": "little bird",
    "qush": "bird",
    "sher": "lion",
    "ayiq": "bear",
    "it": "dog",
    "kuchuk": "puppy",
    "ot": "horse",
    "baliq": "fish",
    "gul": "flower",
    "daraxt": "tree",
    "o'rmon": "forest",
    "dengiz": "ocean",
    "osmon": "sky",
    "quyosh": "sun",
    "oy": "moon",
    "mashina": "car",
    "uy": "house",
    "bola": "child",
    "qiz": "girl",
    "odam": "person",
}
UZ_COMMAND_WORDS = {"rasm", "rasmi", "rasmini", "chiz", "chizib", "ber", "yarat", "qil", "qilib"}
ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "4:3": (1024, 768),
    "3:4": (768, 1024),
}


class MediaServiceError(Exception):
    """Structured error raised by media generation helpers."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _extract_error_detail(resp: httpx.Response) -> str:
    """Extract a readable error message from an HTTP error response."""
    raw = resp.text.strip()
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if parsed.get("detail"):
                return str(parsed["detail"])
            if parsed.get("message"):
                return str(parsed["message"])
    except (json.JSONDecodeError, ValueError):
        pass
    return raw or f"HTTP {resp.status_code} xatosi"


def _extract_image_from_response(data: dict[str, Any]) -> str | None:
    """Extract an image URL or base64 data URI from an OpenRouter response."""
    choices = data.get("choices") or []
    if not choices:
        return None
    message = choices[0].get("message") or {}

    images = message.get("images") or []
    if images and isinstance(images, list):
        first = images[0]
        if isinstance(first, dict):
            url = (first.get("image_url") or {}).get("url") or first.get("url")
            if url:
                return str(url)
        elif isinstance(first, str) and first:
            return first

    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url")
                if url:
                    return str(url)
    elif isinstance(content, str):
        data_uri_match = re.search(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+", content)
        if data_uri_match:
            return data_uri_match.group(0)
        url_match = re.search(r"https?://[^\s)\"'>]+\.(?:png|jpe?g|webp|gif)(?:\?[^\s)\"'>]+)?", content, re.I)
        if url_match:
            return url_match.group(0)

    return None


def _extract_video_from_response(data: dict[str, Any]) -> str | None:
    """Extract a video URL from common external video API response shapes."""
    for key in ("video_url", "url", "output"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list) and val and isinstance(val[0], str):
            return val[0].strip()

    items = data.get("data")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        url = items[0].get("url") or items[0].get("video_url")
        if isinstance(url, str) and url.strip():
            return url.strip()

    return None


def _looks_english(clean_prompt: str) -> bool:
    """Return True if prompt appears to be English already (no Cyrillic or Uzbek cues)."""
    if re.search(r"[\u0400-\u04FF‘’ʻ]", clean_prompt):
        return False
    tokens = re.findall(r"[A-Za-z']+", clean_prompt.lower())
    if not tokens:
        return True
    for t in tokens:
        if t in UZ_FALLBACK_WORDS or t in UZ_WORD_MAP or t in UZ_COMMAND_WORDS:
            return False
        if "o'" in t or "g'" in t:
            return False
    return True


def _fallback_translate_uz(clean_prompt: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9'‘’ʻ-]+", clean_prompt.lower())
    filtered = [t.replace("‘", "'").replace("’", "'").replace("ʻ", "'") for t in tokens if t not in UZ_COMMAND_WORDS]
    if not filtered:
        return clean_prompt
    translated_tokens = []
    for t in filtered:
        if t in UZ_WORD_MAP:
            translated_tokens.append(UZ_WORD_MAP[t])
            continue
        stem = re.sub(r"(cha|lar|ning|ini|ni|ga|da|dan)$", "", t)
        translated_tokens.append(UZ_WORD_MAP.get(stem, t))
    return " ".join(translated_tokens)


async def _translate_via_gtx(client: httpx.AsyncClient, clean_prompt: str) -> str | None:
    """Fast free translation fallback via Google Translate public endpoint."""
    try:
        resp = await client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "uz", "tl": "en", "dt": "t", "q": clean_prompt},
            timeout=8.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                joined = "".join(part[0] for part in data[0] if isinstance(part, list) and part and part[0]).strip()
                if joined and joined.lower() != clean_prompt.lower():
                    return joined
    except Exception as exc:
        logger.warning("[translate_prompt:gtx] error=%r", exc)
    return None


def translate_to_english_prompt(prompt: str) -> str:
    """Synchronously translate common Uzbek prompts via dictionary & word rules."""
    clean = prompt.strip()
    if not clean:
        return clean
    lowered = clean.lower().replace("‘", "'").replace("’", "'").replace("ʻ", "'")
    if lowered in UZ_FALLBACK_WORDS:
        return UZ_FALLBACK_WORDS[lowered]
    if _looks_english(clean):
        return clean
    return _fallback_translate_uz(clean)


async def _translate_via_mymemory(client: httpx.AsyncClient, clean_prompt: str) -> str | None:
    """Secondary free full-sentence translation via MyMemory API."""
    try:
        resp = await client.get(
            "https://api.mymemory.translated.net/get",
            params={"q": clean_prompt, "langpair": "uz|en"},
            timeout=8.0,
        )
        if resp.status_code == 200:
            translated = (resp.json().get("responseData") or {}).get("translatedText", "").strip()
            if translated and translated.lower() != clean_prompt.lower():
                return translated
    except Exception as exc:
        logger.warning("[translate_prompt:mymemory] error=%r", exc)
    return None


async def _translate_prompt_to_english(clean_prompt: str) -> str:
    """Translate Uzbek/non-English image prompt to a vivid English visual prompt."""
    lowered = clean_prompt.lower().strip().replace("‘", "'").replace("’", "'").replace("ʻ", "'")
    if lowered in UZ_FALLBACK_WORDS:
        return UZ_FALLBACK_WORDS[lowered]
    if _looks_english(clean_prompt):
        return clean_prompt

    async with httpx.AsyncClient(timeout=12.0) as client:
        for translator in (_translate_via_gtx, _translate_via_mymemory):
            res_text = await translator(client, clean_prompt)
            if res_text:
                cleaned = re.sub(r"\b(draw|picture of|image of)\b", "", res_text, flags=re.I).strip(" ,.")
                if cleaned and cleaned.lower() != lowered:
                    return cleaned

        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if api_key:
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            for model_id in PROMPT_TRANSLATE_MODELS:
                payload = {
                    "model": model_id,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Translate the user's image request into a concise, vivid English visual prompt "
                                "for an AI image generator. Remove command words like 'chiz', 'rasm', 'rasmini'. "
                                "Do not put quotes or ask to render text. Output ONLY the English prompt."
                            ),
                        },
                        {"role": "user", "content": clean_prompt},
                    ],
                    "max_tokens": 80,
                    "stream": False,
                }
                try:
                    resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
                    if resp.status_code == 200:
                        msg_content = (
                            resp.json()
                            .get("choices", [{}])[0]
                            .get("message", {})
                            .get("content")
                        )
                        translated = (msg_content or "").strip().strip('"\'')
                        if translated and translated.lower() != lowered:
                            return translated
                    else:
                        logger.warning(
                            "[translate_prompt] model=%s status=%s body=%s",
                            model_id,
                            resp.status_code,
                            resp.text[:160],
                        )
                except Exception as exc:
                    logger.warning("[translate_prompt] model=%s error=%r", model_id, exc)

    return _fallback_translate_uz(clean_prompt)


async def _upload_to_cloud_storage(image_bytes: bytes, filename: str, content_type: str) -> str | None:
    """Optionally upload generated image bytes to Cloudinary or a custom upload URL."""
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    upload_preset = os.getenv("CLOUDINARY_UPLOAD_PRESET", "").strip()
    api_key = os.getenv("CLOUDINARY_API_KEY", "").strip()
    api_secret = os.getenv("CLOUDINARY_API_SECRET", "").strip()

    if cloud_name and (upload_preset or (api_key and api_secret)):
        upload_url = f"https://api.cloudinary.com/v1_1/{cloud_name}/image/upload"
        form_data: dict[str, str] = {"folder": os.getenv("CLOUDINARY_FOLDER", "leashai").strip() or "leashai"}
        if upload_preset:
            form_data["upload_preset"] = upload_preset
        else:
            ts = str(int(time.time()))
            to_sign = f"folder={form_data['folder']}&timestamp={ts}{api_secret}"
            form_data["timestamp"] = ts
            form_data["api_key"] = api_key
            form_data["signature"] = hashlib.sha1(to_sign.encode("utf-8")).hexdigest()

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    upload_url,
                    data=form_data,
                    files={"file": (filename, image_bytes, content_type)},
                )
            if resp.status_code == 200:
                secure_url = (resp.json().get("secure_url") or "").strip()
                if secure_url:
                    return secure_url
            logger.warning("[cloud_upload] Cloudinary status=%s body=%s", resp.status_code, resp.text[:160])
        except Exception as exc:
            logger.warning("[cloud_upload] Cloudinary error=%r", exc)

    custom_upload_url = os.getenv("IMAGE_UPLOAD_WEBHOOK_URL", "").strip()
    if custom_upload_url:
        headers: dict[str, str] = {}
        custom_token = os.getenv("IMAGE_UPLOAD_TOKEN", "").strip()
        if custom_token:
            headers["Authorization"] = f"Bearer {custom_token}"
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    custom_upload_url,
                    headers=headers,
                    files={"file": (filename, image_bytes, content_type)},
                )
            if resp.status_code in (200, 201):
                url = (resp.json().get("url") or resp.json().get("secure_url") or "").strip()
                if url:
                    return url
            logger.warning("[cloud_upload] Custom endpoint status=%s", resp.status_code)
        except Exception as exc:
            logger.warning("[cloud_upload] Custom endpoint error=%r", exc)

    return None


async def generate_image(
    prompt: str,
    aspect_ratio: str | None = None,
    style: str | None = None,
) -> dict[str, Any]:
    """Generate an image for free via Pollinations.ai and return a local URL."""
    clean_prompt = prompt.strip()
    raw_prompt = clean_prompt
    if not clean_prompt:
        raise MediaServiceError(400, "Rasm tavsifi (prompt) bo‘sh bo‘lishi mumkin emas")

    english_prompt = await _translate_prompt_to_english(clean_prompt)
    full_prompt = f"{english_prompt}, {style.strip()} style" if style and style.strip() else english_prompt
    full_prompt = f"{full_prompt}, high quality photo, no text, no watermark"
    width, height = ASPECT_RATIOS.get((aspect_ratio or "1:1").strip(), (1024, 1024))
    seed = random.randint(1, 1_000_000_000)
    model = "pollinations/flux"
    encoded_prompt = quote(full_prompt, safe="")
    pollinations_key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    base_url = POLLINATIONS_GEN_URL if pollinations_key else POLLINATIONS_IMAGE_URL
    url = f"{base_url}/{encoded_prompt}"
    params = {"width": width, "height": height, "seed": seed, "nologo": "true"}
    headers = {"Authorization": f"Bearer {pollinations_key}"} if pollinations_key else {}

    logger.info(
        "[generate_image] endpoint=%s raw_prompt=%r translated_prompt=%r final_prompt=%r width=%s height=%s seed=%s model=%s",
        base_url,
        raw_prompt,
        english_prompt,
        full_prompt,
        width,
        height,
        seed,
        model,
    )
    print(
        f"[LeashAI Image Debug] REQUEST endpoint={base_url} raw_prompt={raw_prompt!r} "
        f"translated_prompt={english_prompt!r} final_prompt={full_prompt!r} seed={seed}",
        flush=True,
    )

    try:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            resp = await client.get(url, params=params, headers=headers)
    except httpx.TimeoutException as exc:
        logger.error("[generate_image] ERR Fail: timeout endpoint=%s prompt=%r", base_url, full_prompt)
        raise MediaServiceError(504, "Rasm yaratish vaqti tugadi (timeout)") from exc
    except httpx.HTTPError as exc:
        logger.error("[generate_image] ERR Fail: http_error=%r endpoint=%s", exc, base_url)
        raise MediaServiceError(502, f"Pollinations tarmoq xatosi: {exc}") from exc

    if resp.status_code != 200:
        detail = _extract_error_detail(resp)
        logger.error(
            "[generate_image] ERR Fail: status=%s endpoint=%s detail=%s",
            resp.status_code,
            base_url,
            detail,
        )
        raise MediaServiceError(resp.status_code, detail)

    content_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
    byte_len = len(resp.content or b"")
    if not content_type.startswith("image/") or byte_len <= 1000:
        logger.error(
            "[generate_image] ERR Fail: invalid_image content_type=%s byte_len=%s preview=%r",
            content_type,
            byte_len,
            resp.text[:200] if not content_type.startswith("image/") else "<binary>",
        )
        raise MediaServiceError(502, f"Pollinations yaroqli rasm qaytarmadi ({content_type}, {byte_len} B)")

    GENERATED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ext_map = {"image/png": ".png", "image/webp": ".webp", "image/gif": ".gif"}
    ext = ext_map.get(content_type, ".jpg")
    filename = f"img_{int(time.time())}_{uuid.uuid4().hex[:8]}{ext}"
    file_path = GENERATED_IMAGES_DIR / filename
    if not file_path.exists():
        file_path.write_bytes(resp.content)

    image_url = f"/api/media/images/{filename}"
    cloud_url = await _upload_to_cloud_storage(resp.content, filename, content_type)
    if cloud_url:
        image_url = cloud_url
    logger.info(
        "[generate_image] endpoint=%s raw_prompt=%r translated_prompt=%r final_prompt=%r image_url=%s status_code=%s content_type=%s byte_len=%s",
        base_url,
        clean_prompt,
        english_prompt,
        full_prompt,
        image_url,
        resp.status_code,
        content_type,
        byte_len,
    )
    print(
        f"[LeashAI Image Debug] RESPONSE status_code={resp.status_code} content_type={content_type} "
        f"byte_len={byte_len} image_url={image_url} raw_prompt={clean_prompt!r} "
        f"translated_prompt={english_prompt!r} final_prompt={full_prompt!r}",
        flush=True,
    )
    return {
        "image_url": image_url,
        "file_path": str(file_path),
        "model": model,
        "seed": seed,
        "endpoint": base_url,
        "raw_prompt": raw_prompt,
        "translated_prompt": english_prompt,
        "final_prompt": full_prompt,
    }


async def generate_video(
    prompt: str,
    aspect_ratio: str | None = "16:9",
    duration: int | None = 5,
) -> dict[str, Any]:
    """Generate a video via external VIDEO_API_URL if configured in .env."""
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise MediaServiceError(400, "Video tavsifi (prompt) bo‘sh bo‘lishi mumkin emas")

    api_url = os.getenv("VIDEO_API_URL", "").strip()
    api_key = os.getenv("VIDEO_API_KEY", "").strip()
    model = os.getenv("VIDEO_MODEL", "").strip()

    if not api_url or not api_key:
        return {
            "status": "not_configured",
            "video_url": None,
            "message": "Video API (.env dagi VIDEO_API_URL / VIDEO_API_KEY) hali sozlanmagan. Kalitlar kiritilgach video yaratish avtomatik ishlaydi.",
        }

    payload: dict[str, Any] = {
        "prompt": clean_prompt,
        "aspect_ratio": (aspect_ratio or "16:9").strip(),
        "duration": duration or 5,
    }
    if model:
        payload["model"] = model

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(api_url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise MediaServiceError(504, "Video yaratish vaqti tugadi (timeout)") from exc
    except httpx.HTTPError as exc:
        raise MediaServiceError(502, f"Video API tarmoq xatosi: {exc}") from exc

    if resp.status_code not in (200, 201, 202):
        raise MediaServiceError(resp.status_code, _extract_error_detail(resp))

    data = resp.json()
    video_url = _extract_video_from_response(data)
    if not video_url:
        raise MediaServiceError(502, "Video API tayyor video manzilini qaytarmadi")

    return {
        "status": "completed",
        "video_url": video_url,
        "model": model or "external",
        "message": "Video tayyor!",
    }
