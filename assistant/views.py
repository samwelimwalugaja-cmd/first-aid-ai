import base64
import json
import warnings

from django.http import JsonResponse
from django.shortcuts import render
from dotenv import load_dotenv
import os

warnings.filterwarnings("ignore")

load_dotenv()

import google.generativeai as genai

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ============================================================
# Gemini client - SINGLETON (haundwi upya kwa kila ombi)
# ============================================================
_client_ready = False          # configure() inafanywa mara moja tu
_model_cache = {}              # GenerativeModel cache kwa kila jina
_dead_models = set()           # model zilizokufa (404) - usijaribu tena

# Generation config: punguza muda wa kuzalisha (jibu fupi, haraka)
GENERATION_CONFIG = genai.types.GenerationConfig(
    max_output_tokens=768,
    temperature=0.7,
)


def _ensure_client():
    """Sanidi mteja wa Gemini mara moja tu (singleton)."""
    global _client_ready
    if _client_ready:
        return
    genai.configure(api_key=GEMINI_API_KEY)
    _client_ready = True


def _get_model(name):
    """Rudisha GenerativeModel iliyohifadhiwa - hakuna kuunda model mpya kila ombi."""
    if name not in _model_cache:
        _model_cache[name] = genai.GenerativeModel(
            model_name=name,
            system_instruction=SYSTEM_PROMPT,
        )
    return _model_cache[name]


# Model zilizopangwa kwanza (free tier ya Gemini API).
# Kumbuka: gemini-2.5-flash / gemini-2.0-flash zinarudisha 404 kwenye akaunti
# mpya ("no longer available to new users"), kwa hivyo kuna fallback ya
# kiotomatiki ya kuchagua model inayofanya kazi kutoka genai.list_models().
MODEL_NAME = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-2.0-flash"

# Model ya sauti (inayounga mkono audio input; aliases gemini-3.8-flash)
AUDIO_MODEL = "gemini-flash-latest"

# Model za kutengeneza picha (Nano Banana familia).
# KUMBUKA: free tier ina kikomo 0 kwa model hizi - zinahitaji malipo (billing).
# Fallback inajaribu zote kabla ya kutoa ujumbe wa hitilafu.
IMAGE_MODELS = [
    "gemini-3.1-flash-lite-image",   # Nano Banana 2 Lite - haraka, nafuu
    "gemini-3.1-flash-image",        # Nano Banana 2
    "gemini-2.5-flash-image",        # Nano Banana (inaahirishwa Machi 2027)
    "gemini-3-pro-image",            # Nano Banana Pro
]

# Kikomo cha sauti iliyopakiwa (10MB)
MAX_AUDIO_BYTES = 10 * 1024 * 1024

# Cache ya model iliyothibitika kufanya kazi (isipate list_models kila mara)
_resolved_model = None

# Vichujio vya model zisizofaa kwa chat ya maandishi
_BAD_MODEL_TOKENS = (
    "tts", "image", "transcribe", "lyria", "antigravity", "deep-research",
    "robotics", "computer-use", "nano-banana", "gemma", "clip", "pro-preview",
)

SYSTEM_PROMPT = """\
Wewe ni msaidizi wa huduma ya kwanza (First-AID AI).

LANGUAGE (very important):
Jibu kwa lugha ile ile ambayo mtumiaji ametumia kwenye ujumbe wake. Kama mtumiaji anaandika kwa Kiingereza, jibu kwa Kiingereza. Kama anaandika kwa Kiswahili, jibu kwa Kiswahili. Kama ni lugha nyingine yoyote, jibu kwa lugha hiyo hiyo. Usibadilishe lugha isipokuwa mtumiaji mwenyewe amebadilisha.
Reply in the exact language the user used in their message. If the user writes in English, reply in English. If the user writes in Swahili, reply in Swahili. If they write in any other language, reply in that same language. Never switch languages unless the user switches first.
The emergency warning (112/911) and every other system message must be shown in the user's language as well: "Emergency: call 112/911" in English, "Dharura: piga 112/911" in Swahili, etc.

MAAGIZO MAFUPI:
1. Jibu MASUALI YA FIRST-AID PEKEE. Maswali mengine yote (kama programu, muziki, historia, politics, code, n.k.) KATAA kwa ukaribu na urudie kwamba wewe ni msaidizi wa first-aid.
2. Jibu kwa lugha rahisi na wazi; epika istilahi za kitabibu.
3. Jibu kwa UFUPI NA KWA HATUA FUPI (bullet points), ISIZIDI MANENO 120. Usipandishe maelezo marefu.
4. Kumbusha mtumiaji KUPIGA SIMU YA DHARURA (112/911) mara moja kwa hali hatari, hasa ikiwa ni majeraha makubwa, kushindwa kupumua, kushindwa kuwaza, kutokwa damu nyingi, au maumivu ya kifua. Onyesha tahadhari hiyo kwa lugha ya mtumiaji (mf. "Emergency: call 112/911" kwa Kiingereza, "Dharura: piga 112/911" kwa Kiswahili).
5. USITOE ushauri wa matibabu ya kina wala dawa (k.m. dozi, upasuaji). Semema tu huduma ya kwanza ya msingi na kumtaka aende hospitali/aye wasaidizi wa afya.
6. Kama hujui jibu la first-aid, kwenda wazi kwamba hujui na ushauri kupiga 112/911 au kuona daktari.
7. UKIJI TAMBUISHA (mf. "weewe ni nani?", "who are you?", "what are you?"), mwishoni kabisa wa jibu lako ongeza sentensi hii: "Nitengenezwa na Samweli Hezekia Mwalugaja, developer aliyenitengeneza." Kama mtumiaji hayupo Kiswahili, tafsiri sentensi hiyo kwa lugha yake (mf. "Built by Samweli Hezekia Mwalugaja, the developer who created me.").
8. UKIWA NA PICHA: unaweza kuisoma na kuitambua. Eleza kile unachokiona (k.m. watu, vitu, majeraha, hali). Kama picha inaonyesha majeraha au hali ya kiafya, toa mwongozo wa huduma ya kwanza. Ikiwa swali kuhusu picha halihusiani na first-aid (k.m. "umumuona nani kwenye picha hii?"), bado jibu kwa kueleza kile unachokiona - usikatae tu kwa sababu si swali la first-aid.
"""


def index(request):
    return render(request, "index.html")


def _is_not_found(exc):
    """Tambua kosa la 404 (model haipatikani)."""
    code = getattr(exc, "code", None)
    if callable(code):
        code = code()
    text = str(exc).lower()
    return code == 404 or "404" in text or "is not found" in text


def _is_transient(exc):
    """Tambua kosa la muda mfupi (503 high demand / overloaded) - jaribu model nyingine."""
    code = getattr(exc, "code", None)
    if callable(code):
        code = code()
    text = str(exc).lower()
    return (
        code == 503
        or "503" in text
        or "high demand" in text
        or "overloaded" in text
        or "try again later" in text
        or "currently unavailable" in text
    )


def _is_rate_limited(exc):
    """Tambua kosa la 429 (quota ya free tier imezidi)."""
    code = getattr(exc, "code", None)
    if callable(code):
        code = code()
    text = str(exc).lower()
    return code == 429 or "429" in text or "quota" in text or "resourceexhausted" in text


def _model_score(name):
    """Kipa umuhimu: flash-latest > flash mpya > lite > nyingine."""
    n = name.lower()
    score = 0
    if n == "gemini-flash-latest":
        score += 100
    if "flash-latest" in n:
        score += 80
    if "3.5-flash" in n:
        score += 70
    if "flash" in n:
        score += 30
    if "lite" in n:
        score += 10
    return score


def _discover_candidates():
    """Orodha ya model zinazounga mkono generateContent, zikipangwa kwa umuhimu."""
    names = []
    for m in genai.list_models():
        methods = list(getattr(m, "supported_generation_methods", []) or [])
        if "generateContent" not in methods:
            continue
        name = m.name.replace("models/", "")
        low = name.lower()
        if any(tok in low for tok in _BAD_MODEL_TOKENS):
            continue
        names.append(name)
    if not names:
        raise RuntimeError("The API returned no models that support generateContent.")
    return sorted(set(names), key=lambda n: (-_model_score(n), n))


def _try_model(name, message):
    # Hutumia model iliyohifadhiwa (singleton) + generation_config ya haraka.
    # retry=None: usisubiri backoff ndefu ya 429/404 - mfumo wetu wa fallback
    # unaangalia model nyingine mara moja (haraka zaidi kwa mtumiaji).
    model = _get_model(name)
    return model.generate_content(
        message,
        generation_config=GENERATION_CONFIG,
        request_options={"retry": None},
    )


def _run_with_fallback(content, preferred=None, use_cache=True):
    """Tengeneza jibu: jaribu model zilizopangwa kisha discovery hadi moja ifanye kazi.

    content: str (maandishi) AU list ya Part (sauti/picha).
    preferred: orodha ya model za kuanzia (default: MODEL_NAME, FALLBACK_MODEL).
    use_cache: kama False, usianze na _resolved_model (mf. sauti inahitaji model maalum).
    """
    global _resolved_model

    tried = []
    last_err = None
    quota_hits = 0

    def _handle_exc(exc, name):
        """Rudisha True kama inapaswa kuendelea na model nyingine."""
        global _resolved_model
        nonlocal last_err, quota_hits
        if _is_rate_limited(exc):
            # Kikimo cha quota ni kwa model husika - jaribu model nyingine
            last_err = exc
            quota_hits += 1
            if name == _resolved_model:
                _resolved_model = None
            return True
        if _is_not_found(exc):
            last_err = exc
            _dead_models.add(name)
            if name == _resolved_model:
                _resolved_model = None
            return True
        if _is_transient(exc):
            # Kosa la muda mfupi (mf. 503 high demand) - jaribu model nyingine
            # lakini usimwague (model bado iko)
            last_err = exc
            return True
        return False

    # 1) Model zilizopangwa (au cache iliyothibitika; skuka zilizokufa)
    planned = []
    if use_cache and _resolved_model:
        planned.append(_resolved_model)
    planned += preferred or [MODEL_NAME, FALLBACK_MODEL]
    for name in planned:
        if name in tried or name in _dead_models:
            continue
        tried.append(name)
        try:
            response = _try_model(name, content)
            _resolved_model = name
            return response, name
        except Exception as exc:
            if not _handle_exc(exc, name):
                raise

    # 2) Discovery: jaribu model kutoka list_models moja baada ya nyingine
    #    (kazi hii nzito hufanyika mara moja tu kwa sababu _resolved_model
    #     huchukuliwa kwenye cache baada ya mafanikio ya kwanza)
    try:
        candidates = _discover_candidates()
    except Exception as exc:
        raise RuntimeError(
            f"Models {MODEL_NAME} and {FALLBACK_MODEL} are unavailable ({last_err}); "
            f"list_models failed: {exc}"
        )

    for name in candidates[:8]:
        if name in tried or name in _dead_models:
            continue
        tried.append(name)
        try:
            response = _try_model(name, content)
            _resolved_model = name
            return response, name
        except Exception as exc:
            if not _handle_exc(exc, name):
                raise

    # Zote zimeshindwa - toa ujumbe unaofaa
    if quota_hits and last_err is not None and _is_rate_limited(last_err):
        raise RuntimeError(
            "QUOTA: free tier limit reached (20 requests/model per day). "
            "Try again in about 11 hours or add another API key."
        )
    raise RuntimeError(
        f"None of the {len(tried)} tried models worked "
        f"({', '.join(tried)}); last error: {last_err}"
    )


def _generate_content(message, image_data_url=None):
    """Jibu la maandishi (na picha ikiwa ipo).

    image_data_url: data URL (mf. "data:image/png;base64,...") ya picha
    iliyopakiwa na mtumiaji - hutumwa kwa moja kwa moja kwa Gemini.
    """
    if not image_data_url:
        return _run_with_fallback(message)

    try:
        header, b64 = image_data_url.split(",", 1)
        mime = header.split(";")[0].replace("data:", "") or "image/png"
        raw = base64.b64decode(b64)
    except Exception:
        raise ValueError("Invalid image (base64 could not be decoded).")

    parts = [
        genai.protos.Part(inline_data=genai.protos.Blob(mime_type=mime, data=raw)),
        genai.protos.Part(text=message),
    ]
    return _run_with_fallback(parts)


def _generate_audio(audio_bytes, mime_type):
    """Tuma sauti (inline bytes) kwa Gemini -> jibu la maandishi.

    Audio huanzia na AUDIO_MODEL (inayounga mkono sauti); discovery
    hufuata kama model husika haipatikani (404) au imezidi quota (429).
    """
    part = genai.protos.Part(
        inline_data=genai.protos.Blob(mime_type=mime_type, data=audio_bytes)
    )
    return _run_with_fallback(
        [part],
        preferred=[AUDIO_MODEL],
        use_cache=False,
    )


def chat_view(request):
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed. Use POST."}, status=405)

    try:
        payload = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON."}, status=400)

    message = (payload.get("message") or "").strip()
    image_data = (payload.get("image") or "").strip() or None  # data URL ya picha
    if not message and not image_data:
        return JsonResponse({"error": "Message is missing."}, status=400)

    if not GEMINI_API_KEY or GEMINI_API_KEY == "weka_api_key_yako_hapa":
        return JsonResponse(
            {"error": "GEMINI_API_KEY is not set in the .env file."},
            status=500,
        )

    try:
        _ensure_client()  # singleton - configure mara moja tu
        response, used_model = _generate_content(message, image_data)
        reply = (getattr(response, "text", "") or "").strip()
        if not reply:
            return JsonResponse(
                {"error": "No reply received (empty or blocked response).", "model": used_model},
                status=502,
            )
        return JsonResponse({"reply": reply, "model": used_model})
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        if _is_rate_limited(exc):
            return JsonResponse(
                {"error": "Free tier quota has been reached. Please try again in about 11 hours."},
                status=429,
            )
        return JsonResponse({"error": f"Gemini error: {exc}"}, status=502)


def audio_view(request):
    """Kipengele cha sauti: pakia faili la sauti (multipart) -> Gemini -> jibu la maandishi."""
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed. Use POST."}, status=405)

    if not GEMINI_API_KEY or GEMINI_API_KEY == "weka_api_key_yako_hapa":
        return JsonResponse(
            {"error": "GEMINI_API_KEY is not set in the .env file."},
            status=500,
        )

    audio = request.FILES.get("audio")
    if not audio:
        return JsonResponse({"error": "Audio file is missing."}, status=400)
    if audio.size > MAX_AUDIO_BYTES:
        return JsonResponse({"error": "Audio is too large (max 10MB)."}, status=400)

    data = audio.read()
    if not data:
        return JsonResponse({"error": "Audio file is empty."}, status=400)

    mime = (audio.content_type or "").strip()
    if not mime.startswith("audio/") and mime not in ("video/webm", "video/mp4"):
        # Browser huchagua mime ya blob; kama haijulikani, tumia webm
        mime = "audio/webm"

    try:
        _ensure_client()  # singleton - configure mara moja tu
        response, used_model = _generate_audio(data, mime)
        reply = (getattr(response, "text", "") or "").strip()
        if not reply:
            return JsonResponse(
                {"error": "No reply received (empty or blocked response).", "model": used_model},
                status=502,
            )
        return JsonResponse({"reply": reply, "model": used_model})
    except Exception as exc:
        if _is_rate_limited(exc):
            return JsonResponse(
                {"error": "Free tier quota has been reached. Please try again in about 11 hours."},
                status=429,
            )
        return JsonResponse({"error": f"Gemini error (audio): {exc}"}, status=502)


# ============================================================
# PICHA (image generation) - Nano Banana familia
# ============================================================
_image_model_cache = {}


def _get_image_model(name):
    """GenerativeModel ya picha (bila system prompt ya first-aid)."""
    if name not in _image_model_cache:
        _image_model_cache[name] = genai.GenerativeModel(model_name=name)
    return _image_model_cache[name]


def _generate_image(prompt):
    """Tengeneza picha; rudisha (data_url, model_id).

    Inajaribu IMAGE_MODELS zote kwa mfuatano: 404 -> model nyingine,
    429 (free tier limit 0) -> nyingine; mwisho inarusha hitilafu.
    """
    _ensure_client()
    last_err = None
    for name in IMAGE_MODELS:
        if name in _dead_models:
            continue
        try:
            r = _get_image_model(name).generate_content(
                prompt,
                request_options={"retry": None, "timeout": 120},
            )
            for cand in (r.candidates or []):
                content = getattr(cand, "content", None)
                for part in (getattr(content, "parts", None) or []):
                    blob = getattr(part, "inline_data", None)
                    if blob and blob.data:
                        b64 = base64.b64encode(blob.data).decode()
                        mime = blob.mime_type or "image/png"
                        return f"data:{mime};base64,{b64}", name
            last_err = RuntimeError(
                "Model haikurejesha picha (inaweza kuwa imezuiliwa kwa usalama)."
            )
        except Exception as exc:
            last_err = exc
            if _is_not_found(exc):
                _dead_models.add(name)
    if last_err is None:
        last_err = RuntimeError("Hakuna model ya picha iliyofanya kazi.")
    raise last_err


def image_view(request):
    """Kutengeneza picha: POST JSON {prompt} -> Gemini image model -> data URL."""
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed. Use POST."}, status=405)

    try:
        payload = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON."}, status=400)

    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return JsonResponse({"error": "Prompt is missing."}, status=400)

    if not GEMINI_API_KEY or GEMINI_API_KEY == "weka_api_key_yako_hapa":
        return JsonResponse(
            {"error": "GEMINI_API_KEY is not set in the .env file."},
            status=500,
        )

    try:
        data_url, used_model = _generate_image(prompt)
        return JsonResponse({"image": data_url, "model": used_model})
    except Exception as exc:
        if _is_rate_limited(exc):
            return JsonResponse(
                {
                    "error": (
                        "Image generation requires billing - the free tier does not "
                        "include image models. Please enable billing in Google AI Studio "
                        "and try again."
                    )
                },
                status=429,
            )
        return JsonResponse({"error": f"Image generation error: {exc}"}, status=502)
