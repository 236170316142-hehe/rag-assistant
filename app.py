"""
RAG Document Assistant  —  powered by NVIDIA NIM
=================================================
Run:  python app.py
Open: http://localhost:5000

Set your NVIDIA API key before running:
  PowerShell:  $env:NVIDIA_API_KEY="nvapi-xxxxxxxxxxxx"
  CMD:         set NVIDIA_API_KEY=nvapi-xxxxxxxxxxxx

Supports: PDF, DOCX, TXT, and image files (JPG, PNG, etc.)
For images: Extracts text via OCR and generates descriptions using AI vision.
"""

import os, re, uuid, mimetypes, time
from pathlib import Path
from flask import Flask, request, jsonify, render_template, session, send_from_directory, url_for
import requests
import base64

try:
    import pypdf
    import docx
    from PIL import Image
    import pytesseract
    import numpy as np
    from pymongo import MongoClient
except ImportError as e:
    print(f"Error: Missing dependencies. Please run 'pip install pypdf python-docx Pillow pytesseract numpy pymongo'")
    raise e

try:
    import torch
    from transformers import CLIPModel, CLIPProcessor
    try:
        from transformers import SiglipModel, SiglipProcessor
    except Exception:
        SiglipModel = None
        SiglipProcessor = None
except ImportError:
    torch = None
    CLIPModel = None
    CLIPProcessor = None
    SiglipModel = None
    SiglipProcessor = None

try:
    import firebase_admin
    from firebase_admin import credentials, firestore, storage
except ImportError:
    firebase_admin = None
    credentials = None
    firestore = None
    storage = None

# Configure Tesseract path for Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# ── Config ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config['SESSION_COOKIE_DOMAIN'] = None  # Allow localhost
app.config['SESSION_COOKIE_HTTPONLY'] = False  # Allow JavaScript access for debugging

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
GENERATED_DIR = Path("generated")
GENERATED_DIR.mkdir(exist_ok=True)

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
EMBED_URL = "https://integrate.api.nvidia.com/v1/embeddings"
IMAGE_GEN_URL = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-dev"
MODEL = "meta/llama-3.2-11b-vision-instruct"
EMBED_MODEL = "nvidia/nv-embedqa-e5-v5"

CLIP_MODEL_ID = os.environ.get("CLIP_MODEL_ID", "google/siglip-base-patch16-256")
MAX_IMAGES_PER_SESSION = int(os.environ.get("MAX_IMAGES_PER_SESSION", "200"))
MAX_TOTAL_UPLOAD_MB = int(os.environ.get("MAX_TOTAL_UPLOAD_MB", "200"))
IMAGE_EMBED_MAX_EDGE = int(os.environ.get("IMAGE_EMBED_MAX_EDGE", "512"))
IMAGE_EMBED_BATCH = int(os.environ.get("IMAGE_EMBED_BATCH", "8"))
EMBED_TIMEOUT_S = float(os.environ.get("EMBED_TIMEOUT_S", "15"))
USE_NVIDIA_EMBEDDINGS_MODE = os.environ.get("USE_NVIDIA_EMBEDDINGS", "auto").strip().lower()
CHAT_TIMEOUT_S = float(os.environ.get("CHAT_TIMEOUT_S", "30"))
CHAT_RETRIES = int(os.environ.get("CHAT_RETRIES", "2"))
DESCRIBE_IMAGES_ON_INDEX = os.environ.get("DESCRIBE_IMAGES_ON_INDEX", "0").lower() in ("1", "true", "yes")
BRAND_TAG_CACHE_TTL_S = float(os.environ.get("BRAND_TAG_CACHE_TTL_S", str(7 * 24 * 3600)))
BRAND_TAG_MAX_CANDIDATES = int(os.environ.get("BRAND_TAG_MAX_CANDIDATES", "25"))
BRAND_TAG_MAX_CALLS_PER_ASK = int(os.environ.get("BRAND_TAG_MAX_CALLS_PER_ASK", "8"))
BRAND_TAG_REQUIRE_YES = os.environ.get("BRAND_TAG_REQUIRE_YES", "1").lower() in ("1", "true", "yes")

# Ensure NVIDIA_API_KEY is loaded at import time from environment or .env
_loaded_api_key = None

def get_config_value(key: str, default: str = ""):
    env_value = os.environ.get(key, "")
    if env_value:
        return env_value.strip()

    def get_search_paths():
        cwd = Path.cwd()
        app_dir = Path(__file__).resolve().parent
        seen = set()
        for root in [cwd, app_dir]:
            p = root
            while True:
                dotenv = p / ".env"
                if dotenv not in seen:
                    seen.add(dotenv)
                    yield dotenv
                if p == p.parent:
                    break
                p = p.parent

    for env_path in get_search_paths():
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                cleaned = line.strip()
                if cleaned.startswith(f"{key}=") or cleaned.startswith(f"export {key}="):
                    value = cleaned.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ[key] = value
                    return value
    return default


def get_nvidia_api_key():
    key = get_config_value("NVIDIA_API_KEY")
    if key:
        print(f"DEBUG: loading NVIDIA_API_KEY from configured environment source")
    return key

# Load the key once at import time so the running app sees it immediately.
_loaded_api_key = get_nvidia_api_key()
if _loaded_api_key:
    os.environ["NVIDIA_API_KEY"] = _loaded_api_key


def get_mongo_uri():
    env_uri = os.environ.get("MONGO_URI", "")
    if env_uri:
        return env_uri.strip()

    def get_search_paths():
        cwd = Path.cwd()
        app_dir = Path(__file__).resolve().parent
        seen = set()
        for root in [cwd, app_dir]:
            p = root
            while True:
                dotenv = p / ".env"
                if dotenv not in seen:
                    seen.add(dotenv)
                    yield dotenv
                if p == p.parent:
                    break
                p = p.parent

    for env_path in get_search_paths():
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                cleaned = line.strip()
                if cleaned.startswith("MONGO_URI=") or cleaned.startswith("export MONGO_URI="):
                    uri = cleaned.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ["MONGO_URI"] = uri
                    return uri
    return "mongodb://localhost:27017"


mongo_client = MongoClient(
    get_mongo_uri(),
    serverSelectionTimeoutMS=2000,
    connectTimeoutMS=2000,
    socketTimeoutMS=20000,
)
db = mongo_client["rag_assistant"]
chunks_collection = db["chunks"]
history_collection = db["history"]
images_collection = db["images"]

_clip_cached = {"model": None, "processor": None, "model_id": None}
_mongo_status = {"ok": None, "checked_at": 0.0}

firebase_enabled = False
firebase_bucket = None
firestore_client = None

if firebase_admin is not None:
    firebase_credentials_path = get_config_value("FIREBASE_CREDENTIALS")
    firebase_storage_bucket = get_config_value("FIREBASE_STORAGE_BUCKET")
    firebase_requested = get_config_value("ENABLE_FIREBASE", "").lower() in ("1", "true", "yes")
    if firebase_requested and firebase_credentials_path and firebase_storage_bucket and Path(firebase_credentials_path).exists():
        if not firebase_admin._apps:
            cred = credentials.Certificate(firebase_credentials_path)
            firebase_admin.initialize_app(cred, {"storageBucket": firebase_storage_bucket})
        firebase_bucket = storage.bucket()
        firestore_client = firestore.client()
        firebase_enabled = True


def disable_firebase_runtime(reason: str):
    global firebase_enabled, firebase_bucket, firestore_client
    firebase_enabled = False
    firebase_bucket = None
    firestore_client = None
    print(f"WARNING: Firebase disabled for this run: {reason}")


# ── Helpers ────────────────────────────────────────────────────────────────

def mongo_ok() -> bool:
    now = time.time()
    if _mongo_status["ok"] is not None and (now - float(_mongo_status["checked_at"])) < 3.0:
        return bool(_mongo_status["ok"])
    try:
        mongo_client.admin.command("ping")
        _mongo_status["ok"] = True
    except Exception:
        _mongo_status["ok"] = False
    _mongo_status["checked_at"] = now
    return bool(_mongo_status["ok"])


def require_mongo_or_503():
    if mongo_ok():
        return None
    return (
        jsonify(
            error=(
                "MongoDB is not reachable. Start MongoDB locally or set MONGO_URI to your MongoDB Atlas URI, "
                "then restart the app."
            )
        ),
        503,
    )


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0:
        return vec
    return vec / norm


def get_clip():
    if torch is None or CLIPModel is None or CLIPProcessor is None:
        return None, None
    if (
        _clip_cached["model"] is None
        or _clip_cached["processor"] is None
        or _clip_cached.get("model_id") != CLIP_MODEL_ID
    ):
        model_id = CLIP_MODEL_ID
        if "siglip" in model_id.lower():
            if SiglipModel is None or SiglipProcessor is None:
                raise RuntimeError("SigLIP model requested but SiglipModel/SiglipProcessor not available in transformers.")
            model = SiglipModel.from_pretrained(model_id)
            processor = SiglipProcessor.from_pretrained(model_id)
        else:
            model = CLIPModel.from_pretrained(model_id)
            processor = CLIPProcessor.from_pretrained(model_id)
        model.eval()
        _clip_cached["model"] = model
        _clip_cached["processor"] = processor
        _clip_cached["model_id"] = model_id
    return _clip_cached["model"], _clip_cached["processor"]


def _open_image_for_embed(path: Path) -> Image.Image:
    img = Image.open(str(path)).convert("RGB")
    img.thumbnail((IMAGE_EMBED_MAX_EDGE, IMAGE_EMBED_MAX_EDGE))
    return img


def embed_images_clip(paths: list[Path]) -> list[list[float]]:
    model, processor = get_clip()
    if model is None or processor is None:
        return []
    imgs = [_open_image_for_embed(p) for p in paths]
    inputs = processor(images=imgs, return_tensors="pt")
    with torch.no_grad():
        if hasattr(model, "get_image_features"):
            feats = model.get_image_features(**inputs).cpu().numpy()
        else:
            raise RuntimeError("Loaded embed model does not support get_image_features().")
    feats = np.array([_l2_normalize(f) for f in feats], dtype=float)
    return feats.tolist()


def embed_text_clip(text: str) -> list[float] | None:
    model, processor = get_clip()
    if model is None or processor is None:
        return None
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        if hasattr(model, "get_text_features"):
            feat = model.get_text_features(**inputs).cpu().numpy()[0]
        else:
            raise RuntimeError("Loaded embed model does not support get_text_features().")
    feat = _l2_normalize(np.array(feat, dtype=float))
    return feat.tolist()


def index_session_images(sid: str, image_items: list[dict]):
    if not image_items:
        return 0
    images_collection.insert_many(image_items)
    return len(image_items)


def query_session_images(sid: str, question: str, k: int) -> list[tuple[dict, float]]:
    q_vec = embed_text_clip(question)
    if not q_vec:
        return []
    stored = list(images_collection.find({"session_id": sid, "embed_model": CLIP_MODEL_ID}, {"_id": 0}))
    if not stored:
        return []
    q = np.array(q_vec, dtype=float)
    sims = []
    for img in stored:
        v = np.array(img.get("image_vec") or [], dtype=float)
        if v.size == 0:
            continue
        sim = float(np.dot(q, v))
        sims.append((img, round(sim, 4)))
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:k]

def extract_text(path: Path, ext: str) -> list:
    if ext == ".pdf":
        reader = pypdf.PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append({"page": i, "section": "document_text", "source_kind": "document", "text": text})
        return pages
    if ext in (".docx", ".doc"):
        doc = docx.Document(str(path))
        full_text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [{"page": 1, "section": "document_text", "source_kind": "document", "text": full_text}]
    if ext in (".jpg", ".jpeg", ".png", ".gif", ".bmp"):
        image = Image.open(str(path))
        text = pytesseract.image_to_string(image).strip()
        description = ""
        if DESCRIBE_IMAGES_ON_INDEX:
            try:
                description = describe_image(str(path))
            except Exception as e:
                description = f"Could not generate AI description: {str(e)}"
        chunks = []
        if description.strip():
            chunks.append(
                {
                    "page": 1,
                    "section": "visual_description",
                    "source_kind": "image",
                    "text": f"Visual description: {description.strip()}",
                }
            )
        if text:
            chunks.append(
                {
                    "page": 1,
                    "section": "ocr_text",
                    "source_kind": "image",
                    "text": f"Visible text from image: {text}",
                }
            )
        if not chunks:
            chunks.append(
                {
                    "page": 1,
                    "section": "visual_description",
                    "source_kind": "image",
                    "text": "No visual description or OCR text could be extracted from this image.",
                }
            )
        return chunks
    full_text = path.read_text(encoding="utf-8", errors="replace")
    return [{"page": 1, "section": "document_text", "source_kind": "document", "text": full_text}]


def clamp_chunking(chunk_size: int, overlap: int) -> tuple[int, int]:
    chunk_size = max(20, min(int(chunk_size), 400))
    overlap = max(0, min(int(overlap), chunk_size - 1))
    return chunk_size, overlap


def split_into_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if parts:
        return parts
    return [line.strip() for line in text.splitlines() if line.strip()]


def make_chunks(pages_list: list, filename: str, chunk_size: int = 100, overlap: int = 20) -> list:
    chunks = []
    step = max(1, chunk_size - overlap)
    for page in pages_list:
        local_filename = page.get("local_filename")
        paragraphs = split_into_paragraphs(page["text"])
        for para_index, para in enumerate(paragraphs, start=1):
            words = para.split()
            if not words:
                continue
            chunk_base = {
                "filename": filename,
                "page": page["page"],
                "para": para_index,
                "line": para_index,
                "section": page.get("section", "document_text"),
                "source_kind": page.get("source_kind", "document"),
                "local_filename": local_filename,
            }
            if len(words) <= chunk_size:
                chunk_base["chunk_index"] = 1
                chunk_base["text"] = para
                chunks.append(chunk_base)
                continue
            chunk_index = 1
            for start in range(0, len(words), step):
                piece = words[start : start + chunk_size]
                if not piece:
                    continue
                chunk = chunk_base.copy()
                chunk["chunk_index"] = chunk_index
                chunk["text"] = " ".join(piece)
                chunks.append(chunk)
                chunk_index += 1
                if start + chunk_size >= len(words):
                    break
    return chunks



def call_nvidia(system: str, messages: list) -> str:
    api_key = get_nvidia_api_key()
    if not api_key:
        raise ValueError(
            "NVIDIA_API_KEY is not set.\n"
            "PowerShell:  $env:NVIDIA_API_KEY='nvapi-xxxx'\n"
            "CMD:         set NVIDIA_API_KEY=nvapi-xxxx\n"
            "Or create a .env file with NVIDIA_API_KEY=\"nvapi-xxxx\""
        )
    # NVIDIA NIM uses OpenAI-compatible format
    payload_messages = [{"role": "system", "content": system}] + messages

    last_err = None
    for attempt in range(max(1, CHAT_RETRIES)):
        try:
            resp = requests.post(
                NVIDIA_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "messages": payload_messages,
                    "max_tokens": 1024,
                    "temperature": 0.2,
                    "stream": False,
                },
                timeout=(5, CHAT_TIMEOUT_S),
            )
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                raise RuntimeError(data["error"].get("message") or "Unknown NVIDIA API error")
            return data["choices"][0]["message"]["content"]
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = e
            if attempt < max(1, CHAT_RETRIES) - 1:
                time.sleep(0.6 * (attempt + 1))
                continue
            raise
        except Exception as e:
            last_err = e
            raise
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(data["error"]["message"])
    return data["choices"][0]["message"]["content"]


def local_image_to_data_url(image_path: str) -> str:
    mime_type, _ = mimetypes.guess_type(image_path)
    mime_type = mime_type or "image/jpeg"
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def describe_image(image_path: str) -> str:
    """Describe an image using NVIDIA vision model."""
    image_data_url = local_image_to_data_url(image_path)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image in detail, including any text visible in it."},
                {"type": "image_url", "image_url": {"url": image_data_url}}
            ]
        }
    ]
    
    api_key = get_nvidia_api_key()
    if not api_key:
        return "Could not describe image because NVIDIA_API_KEY is not set."

    for attempt in range(max(1, CHAT_RETRIES)):
        try:
            resp = requests.post(
                NVIDIA_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "messages": messages,
                    "max_tokens": 512,
                    "temperature": 0.2,
                    "stream": False,
                },
                timeout=(5, CHAT_TIMEOUT_S),
            )
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                return "Could not describe image due to API error."
            return data["choices"][0]["message"]["content"]
        except (requests.Timeout, requests.ConnectionError):
            if attempt < max(1, CHAT_RETRIES) - 1:
                time.sleep(0.6 * (attempt + 1))
                continue
            raise


def analyze_images_for_question(question: str, images: list[dict], max_images: int = 5) -> list[dict]:
    """Run per-image analysis (1 image per call) and return structured results."""
    if not images:
        return []
    results: list[dict] = []
    for i, img in enumerate(images[:max_images], start=1):
        local_fn = img.get("local_filename")
        if not local_fn:
            continue
        image_path = UPLOAD_DIR / local_fn
        if not image_path.exists():
            continue

        per_image_system = (
            "You are analyzing ONE uploaded image. "
            "Extract factual details visible in the image (brands, text, objects, labels). "
            "If something is not visible, say 'not visible'. Be concise."
        )
        per_image_user = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Question: {question}\n"
                        f"Analyze image {i} and report only what is visible and relevant."
                    ),
                },
                {"type": "image_url", "image_url": {"url": local_image_to_data_url(str(image_path))}},
            ],
        }
        try:
            ans = call_nvidia(per_image_system, [per_image_user])
            results.append(
                {
                    "rank": i,
                    "filename": img.get("filename"),
                    "local_filename": local_fn,
                    "analysis": ans.strip(),
                }
            )
        except Exception as e:
            results.append(
                {
                    "rank": i,
                    "filename": img.get("filename"),
                    "local_filename": local_fn,
                    "analysis": f"analysis failed ({type(e).__name__})",
                }
            )

    return results


def choose_best_image_for_question(question: str, analyses: list[dict], allowed_local_filenames: set[str] | None = None) -> str | None:
    """Pick the best local_filename based on per-image analyses (text-only call)."""
    if not analyses:
        return None
    system = (
        "You select which uploaded image best matches the user's question, based ONLY on the per-image analyses. "
        "Return ONLY the chosen local_filename (verbatim). If none are relevant, return 'none'."
    )
    bullets = []
    for a in analyses:
        bullets.append(
            f"- local_filename={a.get('local_filename')}; filename={a.get('filename')}; analysis={a.get('analysis')}"
        )
    user = {
        "role": "user",
        "content": f"Question: {question}\n\nCandidates:\n" + "\n".join(bullets),
    }
    try:
        out = call_nvidia(system, [user]).strip().strip('"').strip("'")
    except Exception:
        return None
    if out.lower() == "none":
        return None
    out_name = Path(out).name
    if not allowed_local_filenames:
        return out_name
    if out_name in allowed_local_filenames:
        return out_name

    # The model sometimes returns the original filename (e.g., "2.jpg") instead of the stored local_filename.
    out_low = out_name.lower()
    for a in analyses:
        lf = a.get("local_filename")
        fn = (a.get("filename") or "").lower()
        if lf and (fn == out_low or Path(fn).name == out_low):
            if lf in allowed_local_filenames:
                return lf

    # Fuzzy match by substring against candidates (last resort).
    candidates = [lf for lf in allowed_local_filenames if lf]
    hits = [lf for lf in candidates if out_low and out_low in lf.lower()]
    if len(hits) == 1:
        return hits[0]
    return None


def extract_brand_terms(question: str) -> list[str]:
    q = (question or "").lower()
    brands = [
        "nike",
        "skechers",
        "reebok",
        "adidas",
        "puma",
        "new balance",
        "asics",
        "converse",
        "vans",
        "fila",
        "under armour",
        "underarmour",
    ]
    found = []
    for b in brands:
        if re.search(rf"\\b{re.escape(b)}\\b", q):
            found.append(b)
    return found


def all_supported_brands() -> list[str]:
    # Keep in sync with extract_brand_terms()
    return [
        "nike",
        "skechers",
        "reebok",
        "adidas",
        "puma",
        "new balance",
        "asics",
        "converse",
        "vans",
        "fila",
        "under armour",
        "underarmour",
    ]


def detect_contradicting_brands(sid: str, local_filename: str, requested_brands: list[str]) -> list[str]:
    """
    If the image's OCR/description clearly indicates a different brand than requested,
    treat that as a contradiction to prevent logo-tag hallucinations.
    """
    try:
        sig = image_signal_text(sid, Path(str(local_filename)).name, per_image_results=[])
    except Exception:
        sig = ""
    if not sig:
        return []
    requested = {b.lower() for b in (requested_brands or [])}
    others = []
    for b in all_supported_brands():
        bl = b.lower()
        if bl in requested:
            continue
        if re.search(rf"\b{re.escape(bl)}\b", sig):
            others.append(b)
    return others


def brand_hits_from_text(text: str, brand_terms: list[str]) -> list[str]:
    if not text or not brand_terms:
        return []
    t = text.lower()
    hits = []
    for b in brand_terms:
        if b in t:
            hits.append(b)
    # de-dupe while preserving order
    out = []
    seen = set()
    for h in hits:
        if h not in seen:
            out.append(h)
            seen.add(h)
    return out


def image_signal_text(sid: str, local_filename: str, per_image_results: list[dict]) -> str:
    parts = []
    for r in per_image_results:
        if r.get("local_filename") == local_filename and r.get("analysis"):
            parts.append(str(r.get("analysis")))
    try:
        rows = list(
            chunks_collection.find(
                {
                    "session_id": sid,
                    "source_kind": "image",
                    "local_filename": local_filename,
                    "section": {"$in": ["ocr_text", "visual_description"]},
                },
                {"_id": 0, "text": 1},
            ).limit(6)
        )
        for row in rows:
            if row.get("text"):
                parts.append(row["text"])
    except Exception:
        pass
    return "\n".join(parts).lower()


def pick_best_image_by_brand(sid: str, matched_images: list[dict], per_image_results: list[dict], brand_terms: list[str]) -> str | None:
    if not brand_terms or not matched_images:
        return None
    best = None
    best_hits = 0
    for img in matched_images:
        local_fn = img.get("local_filename")
        if not local_fn:
            continue
        sig = image_signal_text(sid, local_fn, per_image_results)
        hits = sum(1 for b in brand_terms if b in sig)
        if hits > best_hits:
            best_hits = hits
            best = local_fn
    return best if best_hits > 0 else None


def resolve_uploaded_image_url(local_filename: str | None) -> str | None:
    if not local_filename:
        return None
    safe = Path(str(local_filename)).name
    p = UPLOAD_DIR / safe
    if not p.exists():
        return None
    return url_for("uploaded_file", filename=safe)


def ocr_image_text_quick(local_filename: str) -> str:
    """Quick OCR pass used for deterministic brand evidence."""
    try:
        p = UPLOAD_DIR / Path(local_filename).name
        if not p.exists():
            return ""
        img = Image.open(str(p)).convert("RGB")
        img.thumbnail((900, 900))
        txt = pytesseract.image_to_string(img).strip()
        return (txt or "").lower()
    except Exception:
        return ""


def detect_brands_in_image(image_path: Path, brand_terms: list[str]) -> list[str]:
    """Use vision model to detect brand/logo even without readable text."""
    if not brand_terms:
        return []
    api_key = get_nvidia_api_key()
    if not api_key:
        return []
    system = (
        "You are a visual classifier. Identify which of the provided brand names appear in the image as a logo, "
        "wordmark, or distinctive branding. Only answer with brand names from the provided list that you are confident "
        "are present. If none are present, answer 'none'. Return a comma-separated list or 'none'."
    )
    user = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Brands to check: {', '.join(brand_terms)}"},
            {"type": "image_url", "image_url": {"url": local_image_to_data_url(str(image_path))}},
        ],
    }
    try:
        out = call_nvidia(system, [user]).strip().lower()
    except Exception:
        return []
    if out == "none":
        return []
    found = []
    for b in brand_terms:
        if b.lower() in out:
            found.append(b)
    dedup = []
    for b in found:
        if b not in dedup:
            dedup.append(b)
    return dedup


def brand_cues(brand: str) -> str:
    b = (brand or "").lower()
    cues = {
        "nike": "Look for the Nike swoosh, 'NIKE' wordmark, or 'Just Do It'.",
        "adidas": "Look for Adidas three stripes, trefoil logo, or 'adidas' wordmark.",
        "skechers": "Look for 'SKECHERS' wordmark or Skechers 'S' logo.",
        "reebok": "Look for Reebok vector logo or 'Reebok' wordmark.",
        "puma": "Look for the Puma cat logo or 'PUMA' wordmark.",
        "new balance": "Look for the 'NB' logo or 'New Balance' wordmark.",
        "asics": "Look for 'ASICS' wordmark.",
        "converse": "Look for the Converse star/chevron or 'Converse' wordmark.",
        "vans": "Look for 'Vans' wordmark (often with extended V).",
        "fila": "Look for 'FILA' wordmark.",
        "under armour": "Look for the Under Armour 'UA' logo or 'Under Armour' wordmark.",
        "underarmour": "Look for the Under Armour 'UA' logo or 'Under Armour' wordmark.",
    }
    return cues.get(b, "Look for the brand's logo or wordmark.")


def detect_brand_binary(image_path: Path, brand: str) -> bool | None:
    """
    Brand-specific yes/no check. Returns True/False when confident, None when uncertain.
    """
    api_key = get_nvidia_api_key()
    if not api_key:
        return None
    b = (brand or "").strip()
    if not b:
        return None
    system = (
        "You are a careful visual verifier. Answer with exactly one token: YES, NO, or UNSURE. "
        "Only answer YES if you are confident the brand is present in the image."
    )
    user = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": (
                    f"Question: Does this image show the brand '{b}'?\n"
                    f"Guidance: {brand_cues(b)}\n"
                    "Answer YES/NO/UNSURE."
                ),
            },
            {"type": "image_url", "image_url": {"url": local_image_to_data_url(str(image_path))}},
        ],
    }
    try:
        out = call_nvidia(system, [user]).strip().upper()
    except Exception:
        return None
    if out.startswith("YES"):
        return True
    if out.startswith("NO"):
        return False
    return None


def get_or_update_brand_tags_for_candidates(
    sid: str,
    candidates: list[dict],
    brand_terms: list[str],
) -> dict:
    """
    Ensure brand_tags exist for candidate images by using cached tags in Mongo when fresh,
    otherwise calling the vision model (rate-limited per ask).
    Returns: map local_filename -> brand_tags(list).
    """
    now = time.time()
    out: dict = {}
    calls = 0
    for img in candidates[:BRAND_TAG_MAX_CANDIDATES]:
        lf = img.get("local_filename")
        if not lf:
            continue
        safe = Path(str(lf)).name

        doc = images_collection.find_one(
            {"session_id": sid, "local_filename": safe},
            {"_id": 0, "brand_tags": 1, "brand_tags_updated_at": 1, "brand_scores": 1},
        )
        cached = (doc or {}).get("brand_tags") or []
        updated_at = float((doc or {}).get("brand_tags_updated_at") or 0.0)
        brand_scores = (doc or {}).get("brand_scores") or {}
        fresh = bool(cached) and (now - updated_at) < BRAND_TAG_CACHE_TTL_S
        if fresh:
            out[safe] = cached
            continue

        if calls >= BRAND_TAG_MAX_CALLS_PER_ASK:
            continue

        image_path = UPLOAD_DIR / safe
        if not image_path.exists():
            continue

        # Prefer brand-specific verification, and cross-check common confusers to reduce false positives.
        verify_brands = []
        for b in (brand_terms or []):
            if b and b not in verify_brands:
                verify_brands.append(b)
        for b in ["skechers", "nike", "adidas", "reebok", "puma"]:
            if b not in verify_brands:
                verify_brands.append(b)
        verify_brands = verify_brands[:5]

        tags = []
        new_scores = dict(brand_scores)
        for b in verify_brands:
            if calls >= BRAND_TAG_MAX_CALLS_PER_ASK:
                break
            verdict = detect_brand_binary(image_path, b)
            calls += 1
            if verdict is True:
                tags.append(b)
                new_scores[b] = True
            elif verdict is False:
                new_scores[b] = False
            else:
                new_scores[b] = None

        # If we requested a brand, require a YES for that brand.
        # This prevents "adidas" tags on a clearly Skechers image.
        if brand_terms:
            requested_yes = [b for b in brand_terms if new_scores.get(b) is True]
            if not requested_yes:
                tags = [t for t in tags if t in requested_yes]

        out[safe] = tags
        try:
            images_collection.update_one(
                {"session_id": sid, "local_filename": safe},
                {"$set": {"brand_tags": tags, "brand_scores": new_scores, "brand_tags_updated_at": now}},
                upsert=False,
            )
        except Exception:
            pass

    return out


def brand_evidence_for_candidates(matched_images: list[dict], brand_terms: list[str]) -> dict:
    """Return evidence counts per local_filename based on OCR text."""
    out = {}
    if not matched_images or not brand_terms:
        return out
    for img in matched_images[:8]:
        lf = img.get("local_filename")
        if not lf:
            continue
        txt = ocr_image_text_quick(lf)
        hits = [b for b in brand_terms if b in txt]
        out[lf] = {"hits": hits, "ocr": txt[:400]}
    return out


def annotate_matches_with_brand_evidence(
    sid: str,
    matched_images: list[dict],
    per_image_results: list[dict],
    brand_terms: list[str],
) -> dict:
    """Annotate matched_images in-place; return summary map local_filename -> hits."""
    analysis_map = {r.get("local_filename"): (r.get("analysis") or "") for r in per_image_results if r.get("local_filename")}
    ocr_ev = brand_evidence_for_candidates(matched_images, brand_terms)
    summary = {}
    for img in matched_images:
        lf = img.get("local_filename")
        if not lf:
            continue
        analysis_text = analysis_map.get(lf, "")
        analysis_hits = brand_hits_from_text(analysis_text, brand_terms)
        ocr_hits = list((ocr_ev.get(lf) or {}).get("hits") or [])
        hits = []
        for h in analysis_hits + ocr_hits:
            if h not in hits:
                hits.append(h)
        img["brand_hits"] = hits
        # Only confirm if the detected brand matches what the question asked for.
        requested_hits = [b for b in brand_terms if b in hits] if brand_terms else hits
        img["requested_brand_hits"] = requested_hits
        img["brand_confirmed"] = bool(requested_hits) if brand_terms else bool(hits)
        summary[lf] = hits
    return summary


def get_embedding(text: str, input_type: str) -> list:
    # Default: use NVIDIA embeddings when API key is present (better retrieval quality).
    # Set USE_NVIDIA_EMBEDDINGS=0 to force local; =1 to force NVIDIA.
    api_key = get_nvidia_api_key()
    if USE_NVIDIA_EMBEDDINGS_MODE in ("0", "false", "no", "off"):
        return get_local_embedding(text)
    if not api_key:
        return get_local_embedding(text)
    # If explicitly forced on, or auto with key, use NVIDIA.
    if USE_NVIDIA_EMBEDDINGS_MODE in ("1", "true", "yes", "on", "auto"):
        pass
    else:
        return get_local_embedding(text)

    try:
        resp = requests.post(
            EMBED_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": EMBED_MODEL,
                "input": [text],
                "input_type": input_type,
            },
            timeout=(5, EMBED_TIMEOUT_S),
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Embedding request failed ({resp.status_code}): {resp.text}"
            )
        data = resp.json()
        return data["data"][0]["embedding"]
    except Exception as e:
        print(f"WARNING: Falling back to local embeddings: {e}")
        return get_local_embedding(text)


def get_local_embedding(text: str, dims: int = 384) -> list:
    vec = np.zeros(dims, dtype=float)
    tokens = re.findall(r"\w+", (text or "").lower())
    if not tokens:
        return vec.tolist()

    for token in tokens:
        vec[hash(token) % dims] += 1.0

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def clear_session_data(sid: str):
    chunks_collection.delete_many({"session_id": sid})
    history_collection.delete_many({"session_id": sid})
    images_collection.delete_many({"session_id": sid})
    if firestore_client is not None:
        try:
            files_ref = firestore_client.collection("rag_sessions").document(sid).collection("files").stream(timeout=2)
            for file_doc in files_ref:
                file_doc.reference.delete(timeout=2)
            firestore_client.collection("rag_sessions").document(sid).delete(timeout=2)
        except Exception as e:
            print(f"WARNING: Firestore cleanup skipped: {e}")
            disable_firebase_runtime(str(e))


def store_history(sid: str, role: str, content: str):
    history_collection.insert_one(
        {
            "session_id": sid,
            "role": role,
            "content": content,
            "created_at": uuid.uuid4().hex,
        }
    )


def get_history(sid: str, limit: int = 10):
    rows = list(
        history_collection.find(
            {"session_id": sid},
            {"_id": 0, "role": 1, "content": 1},
        ).limit(limit * 2)
    )
    return rows[-(limit * 2) :]


def index_session_chunks(sid: str, chunks: list, source: str):
    docs = []
    total_words = 0
    for chunk in chunks:
        embedding = get_embedding(chunk["text"], input_type="passage")
        total_words += len(chunk["text"].split())
        docs.append(
            {
                "session_id": sid,
                "source": source,
                "filename": chunk["filename"],
                "page": chunk["page"],
                "para": chunk["para"],
                "line": chunk["line"],
                "chunk_index": chunk["chunk_index"],
                "section": chunk.get("section", "document_text"),
                "source_kind": chunk.get("source_kind", "document"),
                "local_filename": chunk.get("local_filename"),
                "text": chunk["text"],
                "embedding": embedding,
            }
        )
    if docs:
        chunks_collection.insert_many(docs)
    return total_words


def query_session_chunks(sid: str, question: str, k: int):
    q_emb = get_embedding(question, input_type="query")
    stored_chunks = list(chunks_collection.find({"session_id": sid}))
    similarities = []
    for chunk in stored_chunks:
        sim = cosine_similarity(q_emb, chunk["embedding"])
        similarities.append((chunk, round(float(sim), 4)))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:k]


def select_diverse_hits(ranked_hits: list, k: int) -> list:
    selected = []
    seen_keys = set()
    seen_images = set()

    for chunk, score in ranked_hits:
        dedupe_key = (
            chunk.get("filename"),
            chunk.get("page"),
            chunk.get("para"),
            chunk.get("section"),
            chunk.get("chunk_index"),
        )
        if dedupe_key in seen_keys:
            continue

        local_filename = chunk.get("local_filename")
        if chunk.get("source_kind") == "image" and local_filename:
            if local_filename in seen_images and len(selected) < max(2, k - 1):
                continue
            seen_images.add(local_filename)

        seen_keys.add(dedupe_key)
        selected.append((chunk, score))
        if len(selected) >= k:
            break

    return selected


def get_query_intent(question: str) -> dict:
    q = question.lower()
    return {
        "generate_image": bool(re.search(r"\b(generate|create|make|draw|design)\b.*\b(image|picture|photo|art|illustration)\b", q)),
        "show_images": bool(re.search(r"\b(show|display|see|view)\b.*\b(image|images|picture|pictures|photo|photos)\b", q)),
    }


def build_multimodal_user_message(question: str, context: str, matched_images: list) -> dict:
    content = [
        {
            "type": "text",
            "text": (
                "Use only the provided retrieved context and images.\n\n"
                f"Retrieved context:\n{context}\n\n"
                f"Question: {question}"
            ),
        }
    ]
    # NVIDIA vision chat endpoint allows at most 1 image per prompt.
    if matched_images:
        image = matched_images[0]
        image_path = UPLOAD_DIR / image["local_filename"]
        if image_path.exists():
            content.append({"type": "image_url", "image_url": {"url": local_image_to_data_url(str(image_path))}})
    return {"role": "user", "content": content}


def generate_image_from_prompt(prompt: str, sid: str) -> dict:
    api_key = get_nvidia_api_key()
    if not api_key:
        return {"error": "NVIDIA_API_KEY is not set, so image generation is unavailable."}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    payload = {
        "prompt": prompt,
        "num_inference_steps": 30,
        "guidance_scale": 7.5,
    }

    try:
        resp = requests.post(IMAGE_GEN_URL, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.HTTPError as e:
        detail = e.response.text if e.response is not None else str(e)
        return {"error": f"Image generation API error: {detail}"}
    except Exception as e:
        return {"error": str(e)}

    filename = f"{sid}-{uuid.uuid4()}-generated.png"
    output_path = GENERATED_DIR / filename

    content_type = resp.headers.get("Content-Type", "")
    if content_type.startswith("image/"):
        output_path.write_bytes(resp.content)
    else:
        try:
            data = resp.json()
        except ValueError:
            return {"error": "Image generation response was not JSON or image bytes."}

        image_b64 = data.get("image") or data.get("artifacts", [{}])[0].get("base64")
        if not image_b64:
            return {"error": "Image generation response did not contain image data."}
        output_path.write_bytes(base64.b64decode(image_b64))

    return {
        "prompt": prompt,
        "local_filename": filename,
        "local_url": url_for("generated_file", filename=filename),
    }


def format_section_label(section: str) -> str:
    labels = {
        "document_text": "Document text",
        "visual_description": "Visual description",
        "ocr_text": "Visible text",
    }
    return labels.get(section, section.replace("_", " ").title())


def sync_session_to_firestore(sid: str, payload: dict):
    if firestore_client is None:
        return
    try:
        firestore_client.collection("rag_sessions").document(sid).set(payload, merge=True, timeout=2)
    except Exception as e:
        print(f"WARNING: Firestore sync skipped: {e}")
        disable_firebase_runtime(str(e))


def upload_file_to_firebase(sid: str, original_name: str, local_path: Path, content_type: str | None = None):
    if firebase_bucket is None or firestore_client is None:
        return None

    try:
        upload_id = str(uuid.uuid4())
        safe_name = Path(original_name).name or "uploaded-file"
        blob_path = f"rag-assistant/{sid}/{upload_id}-{safe_name}"
        blob = firebase_bucket.blob(blob_path)
        blob.upload_from_filename(str(local_path), content_type=content_type)

        metadata = {
            "upload_id": upload_id,
            "filename": safe_name,
            "storage_path": blob_path,
            "bucket": firebase_bucket.name,
            "content_type": content_type or "application/octet-stream",
            "size_bytes": local_path.stat().st_size,
            "uploaded_at": uuid.uuid4().hex,
            "signed_url": get_firebase_signed_url(blob_path),
        }
        firestore_client.collection("rag_sessions").document(sid).collection("files").document(upload_id).set(metadata, timeout=2)
        return metadata
    except Exception as e:
        print(f"WARNING: Firebase upload skipped: {e}")
        disable_firebase_runtime(str(e))
        return None



def get_firebase_signed_url(blob_path: str, expiration_days: int = 7):
    """Generate signed URL for Firebase Storage blob."""
    if firebase_bucket is None:
        return None
    from datetime import timedelta
    try:
        blob = firebase_bucket.blob(blob_path)
        url = blob.generate_signed_url(
            version="v4",
            expiration=timedelta(days=expiration_days),
            method="GET"
        )
        return url
    except Exception as e:
        print(f"WARNING: Firebase signed URL skipped: {e}")
        disable_firebase_runtime(str(e))
        return None


# ── Routes ──


@app.route("/")
def index():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return render_template("index.html")


@app.route("/debug/session/<sid>/image-brands", methods=["GET"])
def debug_image_brands(sid):
    gate = require_mongo_or_503()
    if gate is not None:
        return gate
    docs = list(
        images_collection.find(
            {"session_id": sid},
            {"_id": 0, "filename": 1, "local_filename": 1, "brand_tags": 1, "brand_scores": 1, "embed_model": 1},
        ).sort("created_at", 1)
    )
    return jsonify(images=docs)


@app.route("/_health", methods=["GET", "POST"])
def health():
    return jsonify(ok=True), 200


@app.route("/index-text", methods=["POST"])
def index_text():
    sid = session.setdefault("sid", str(uuid.uuid4()))
    gate = require_mongo_or_503()
    if gate is not None:
        return gate
    body = request.get_json(force=True)
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify(error="No text provided."), 400

    clear_session_data(sid)

    chunk_size, overlap = clamp_chunking(body.get("chunk_size", 100), body.get("overlap", 20))
    pages_list = [{"page": 1, "text": text}]
    chunks = make_chunks(pages_list, filename="Pasted text", chunk_size=chunk_size, overlap=overlap)
    total_words = index_session_chunks(sid, chunks, "Pasted text")
    sync_session_to_firestore(
        sid,
        {
            "session_id": sid,
            "source": "Pasted text",
            "source_type": "text",
            "firebase_enabled": firebase_enabled,
            "chunks": len(chunks),
            "words": total_words,
        },
    )

    return jsonify(
        chunks=len(chunks),
        words=total_words,
        avg=round(total_words / max(len(chunks), 1)),
        source="Pasted text",
        firebase_enabled=firebase_enabled,
        session_id=sid,  # Return session ID
    )


@app.route("/index-file", methods=["POST"])
def index_file():
    sid = session.setdefault("sid", str(uuid.uuid4()))
    gate = require_mongo_or_503()
    if gate is not None:
        return gate
    print(f"DEBUG: Upload session ID = {sid}")
    files = request.files.getlist("file")
    if not files or all(f.filename == '' for f in files):
        return jsonify(error="No files uploaded."), 400

    if request.content_length and request.content_length > MAX_TOTAL_UPLOAD_MB * 1024 * 1024:
        return jsonify(error=f"Upload too large. Max total upload is {MAX_TOTAL_UPLOAD_MB} MB."), 413

    chunk_size, overlap = clamp_chunking(request.form.get("chunk_size", 100), request.form.get("overlap", 20))
    clear_session_data(sid)
    all_chunks = []
    processed_files = 0
    firebase_files = []
    image_embed_queue: list[tuple[Path, str]] = []
    image_metadocs: list[dict] = []
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in (".pdf", ".txt", ".docx", ".doc", ".jpg", ".jpeg", ".png", ".gif", ".bmp"):
            continue  # Skip unsupported files instead of erroring
        safe_name = Path(f.filename).stem
        persistent_path = UPLOAD_DIR / f"{sid}-{uuid.uuid4()}-{safe_name}{ext}"
        f.save(persistent_path)
        
        # Optional Firebase
        firebase_meta = None
        if firebase_enabled:
            firebase_meta = upload_file_to_firebase(sid, f.filename, persistent_path, f.mimetype)
            if firebase_meta:
                firebase_files.append(firebase_meta)
        
        pages_list = extract_text(persistent_path, ext)
        # Add local_filename to chunks for image files
        if ext in (".jpg", ".jpeg", ".png", ".gif", ".bmp"):
            for page in pages_list:
                page["local_filename"] = persistent_path.name
            image_embed_queue.append((persistent_path, f.filename))

        text = " ".join(p["text"] for p in pages_list)
        if not text.strip():
            continue
        chunks = make_chunks(pages_list, filename=f.filename, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            continue
        all_chunks.extend(chunks)
        processed_files += 1

    if not all_chunks:
        return jsonify(error="Could not extract text from any files."), 400

    if image_embed_queue:
        existing_images = images_collection.count_documents({"session_id": sid})
        remaining = max(0, MAX_IMAGES_PER_SESSION - int(existing_images))
        image_embed_queue = image_embed_queue[:remaining]

        image_paths = [p for p, _ in image_embed_queue]
        for i in range(0, len(image_paths), max(1, IMAGE_EMBED_BATCH)):
            batch_paths = image_paths[i : i + max(1, IMAGE_EMBED_BATCH)]
            vecs = embed_images_clip(batch_paths)
            if not vecs:
                break
            for (path, original_name), vec in zip(image_embed_queue[i : i + max(1, IMAGE_EMBED_BATCH)], vecs):
                image_metadocs.append(
                    {
                        "session_id": sid,
                        "filename": original_name,
                        "local_filename": path.name,
                        "image_vec": vec,
                        "embed_model": CLIP_MODEL_ID,
                        "created_at": time.time(),
                    }
                )

        if image_metadocs:
            index_session_images(sid, image_metadocs)

    source = f"{processed_files} documents"
    total_words = index_session_chunks(sid, all_chunks, source)
    sync_session_to_firestore(
        sid,
        {
            "session_id": sid,
            "source": source,
            "source_type": "files",
            "firebase_enabled": firebase_enabled,
            "chunks": len(all_chunks),
            "words": total_words,
            "files_count": processed_files,
            "files": firebase_files,
        },
    )

    return jsonify(
        files=processed_files,
        chunks=len(all_chunks),
        words=total_words,
        avg=round(total_words / len(all_chunks)) if all_chunks else 0,
        source=source,
        firebase_enabled=firebase_enabled,
        firebase_files=firebase_files,
        session_id=sid,
    )


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/generated/<path:filename>")
def generated_file(filename):
    return send_from_directory(GENERATED_DIR, filename)


@app.route("/session/<sid>/images", methods=["GET"])
def get_session_images(sid):
    gate = require_mongo_or_503()
    if gate is not None:
        return gate
    image_docs = list(images_collection.find({"session_id": sid}, {"_id": 0}).sort("created_at", -1).limit(50))
    images = []
    for doc in image_docs:
        if doc.get("local_filename"):
            images.append(
                {
                    "filename": doc.get("filename"),
                    "local_filename": doc.get("local_filename"),
                    "image_url": url_for("uploaded_file", filename=doc.get("local_filename")),
                }
            )
    return jsonify(images=images)

@app.route("/ask", methods=["POST"])
def ask():
    body = request.get_json(silent=True) or request.form or {}
    # Try session first, then check for session_id in request
    sid = session.get("sid") or body.get("session_id")
    print(f"DEBUG: All session keys: {list(session.keys())}")
    print(f"DEBUG: Session ID from session: {session.get('sid')}")
    print(f"DEBUG: Session ID from request: {body.get('session_id') if body else 'No body'}")
    print(f"DEBUG: Final Session ID = {sid}")
    if not sid:
        return jsonify(error="No session. Please index a document first."), 400
    gate = require_mongo_or_503()
    if gate is not None:
        return gate

    question = (body.get("question") or "").strip()
    if not question:
        return jsonify(error="Empty question."), 400

    total_chunks = chunks_collection.count_documents({"session_id": sid})
    print(f"DEBUG: Stored Mongo chunks = {total_chunks}")
    if not total_chunks:
        return jsonify(error="No document indexed yet."), 400

    k = min(int(body.get("k", 6)), total_chunks)
    ranked_hits = query_session_chunks(sid, question, min(max(k * 3, 10), total_chunks))
    hits = select_diverse_hits(ranked_hits, k)
    intent = get_query_intent(question)

    def chunk_label(item):
        base = f"File: {item['filename']}"
        if item.get("source_kind") == "image":
            return (
                f"{base}, Type: Image, Section: {format_section_label(item.get('section', 'visual_description'))}, "
                f"Para: {item['para']}, Line: {item['line']}"
            )
        return (
            f"{base}, Page: {item['page']}, Section: {format_section_label(item.get('section', 'document_text'))}, "
            f"Para: {item['para']}, Line: {item['line']}"
        )

    context_parts = []
    matched_images = []
    matched_image_urls = []
    specific_image = None

    q_lower = question.lower()
    image_match = re.search(r"show\s+(?:the\s+)?(?:image|picture|photo)\s+(\d+|first|second|third|last)", q_lower)
    filename_match = re.search(r"""(?:image|show)\s+["']?([^"']+\.(?:png|jpg|jpeg))["']?""", q_lower)

    # Specific image selection uses the per-image index (one doc per uploaded image).
    if image_match:
        img_num = image_match.group(1)
        num_map = {"first": 0, "second": 1, "third": 2, "last": -1}
        idx = num_map.get(img_num, int(img_num) - 1 if img_num.isdigit() else None)
        image_docs = list(images_collection.find({"session_id": sid}, {"_id": 0}).sort("created_at", 1))
        if image_docs and idx is not None and -len(image_docs) <= idx < len(image_docs):
            chosen = image_docs[idx]
            if chosen.get("local_filename"):
                specific_image = {
                    "filename": chosen.get("filename"),
                    "local_filename": chosen.get("local_filename"),
                    "image_url": url_for("uploaded_file", filename=chosen.get("local_filename")),
                }
    elif filename_match:
        target_fn = filename_match.group(1).lower()
        image_docs = list(images_collection.find({"session_id": sid}, {"_id": 0}))
        for doc in image_docs:
            if (doc.get("filename") or "").lower() == target_fn or (doc.get("local_filename") or "").lower() == target_fn:
                if doc.get("local_filename"):
                    specific_image = {
                        "filename": doc.get("filename"),
                        "local_filename": doc.get("local_filename"),
                        "image_url": url_for("uploaded_file", filename=doc.get("local_filename")),
                    }
                break

    brand_terms_for_q = extract_brand_terms(question)

    # Visual-semantic retrieval of relevant uploaded images (SigLIP/CLIP text->image).
    # Use a larger pool for brand queries because embeddings can miss logos.
    visual_k = 20 if brand_terms_for_q else 8
    visual_hits = query_session_images(sid, question, visual_k)
    for img_doc, score in visual_hits:
        if not img_doc.get("local_filename"):
            continue
        image_url = url_for("uploaded_file", filename=img_doc["local_filename"])
        if image_url in matched_image_urls:
            continue
        matched_image_urls.append(image_url)
        matched_images.append(
            {
                "filename": img_doc.get("filename"),
                "local_filename": img_doc.get("local_filename"),
                "image_url": image_url,
                "section": "visual_match",
                "score": score,
            }
        )

    for item, _ in hits:
        image_url = None
        if item.get("source_kind") == "image" and item.get("local_filename"):
            image_url = url_for("uploaded_file", filename=item["local_filename"])
            # Fallback: if CLIP retrieval isn't available/empty, still surface images
            # that were retrieved as part of the text+image chunk search.
            if image_url not in matched_image_urls:
                matched_image_urls.append(image_url)
                matched_images.append(
                    {
                        "filename": item.get("filename"),
                        "local_filename": item.get("local_filename"),
                        "image_url": image_url,
                        "section": item.get("section", "visual_description"),
                        "score": _,
                    }
                )

        context_entry = f"[{chunk_label(item)}]"
        if image_url:
            context_entry += f"\nIMAGE_VIEW_URL: {image_url}"
        context_entry += f"\n{item['text']}"
        context_parts.append(context_entry)

    context = "\n\n".join(context_parts)

    # Improve accuracy for multi-image questions: analyze each matched image individually (API limit: 1 image/prompt),
    # then (a) reorder matched_images so the best match is first, and (b) feed the analyses back into final context.
    per_image_results = []
    best_local = None
    if matched_images:
        per_image_results = analyze_images_for_question(question, matched_images, max_images=5)
        brand_terms = extract_brand_terms(question)

        # For brand queries, run logo detection over a wider candidate set than embedding top-K.
        # This is the only reliable way to match when the brand isn't readable as text.
        if brand_terms:
            all_image_candidates = list(
                images_collection.find({"session_id": sid}, {"_id": 0, "filename": 1, "local_filename": 1})
                .sort("created_at", 1)
                .limit(BRAND_TAG_MAX_CANDIDATES)
            )
        else:
            all_image_candidates = matched_images

        # Extra: cacheable logo/brand detection via vision model, so we can match even when text isn't readable.
        brand_tags_map = get_or_update_brand_tags_for_candidates(sid, all_image_candidates, brand_terms) if brand_terms else {}
        for m in matched_images:
            lf = m.get("local_filename")
            if lf and lf in brand_tags_map:
                m["brand_tags"] = brand_tags_map.get(lf) or []

        # If we found any images in the session with the requested brand tag, prefer those as matches.
        if brand_terms and brand_tags_map:
            tagged = []
            for cand in all_image_candidates:
                lf = cand.get("local_filename")
                if not lf:
                    continue
                tags = brand_tags_map.get(Path(str(lf)).name) or brand_tags_map.get(lf) or []
                if any(bt in tags for bt in brand_terms):
                    contradictions = detect_contradicting_brands(sid, lf, brand_terms)
                    if contradictions:
                        # Example: OCR says "skechers" but vision tagging guessed "adidas".
                        # In that case, do not treat this as a valid requested-brand match.
                        continue
                    tagged.append(
                        {
                            "filename": cand.get("filename"),
                            "local_filename": Path(str(lf)).name,
                            "image_url": url_for("uploaded_file", filename=Path(str(lf)).name),
                            "section": "brand_tag",
                            "score": 1.0,
                            "brand_tags": tags,
                        }
                    )
            if tagged:
                matched_images = tagged[:8]
                matched_image_urls = [m["image_url"] for m in matched_images if m.get("image_url")]

        brand_summary = annotate_matches_with_brand_evidence(sid, matched_images, per_image_results, brand_terms)

        # Evidence-driven top image:
        # - If brand terms are present, prefer images where the brand is confirmed (vision analysis and/or OCR).
        # - Otherwise fall back to the selector, then CLIP ordering.
        if brand_terms:
            confirmed = [m for m in matched_images if m.get("brand_confirmed")]
            # Consider cached vision brand_tags as confirmation as well.
            for m in matched_images:
                if m.get("brand_tags"):
                    merged = []
                    for h in (m.get("brand_hits") or []) + (m.get("brand_tags") or []):
                        if h not in merged:
                            merged.append(h)
                    m["brand_hits"] = merged
                    requested = [b for b in brand_terms if b in merged]
                    m["requested_brand_hits"] = requested
                    m["brand_confirmed"] = bool(requested)
            confirmed = [m for m in matched_images if m.get("brand_confirmed")]
            if confirmed:
                # highest number of hits, then highest similarity score
                confirmed.sort(
                    key=lambda m: (len(m.get("requested_brand_hits") or []), float(m.get("score") or 0.0)),
                    reverse=True,
                )
                best_local = confirmed[0].get("local_filename")
            else:
                best_local = None

        if not best_local:
            best_local = pick_best_image_by_brand(sid, matched_images, per_image_results, brand_terms)
        if not best_local:
            allowed = {m.get("local_filename") for m in matched_images if m.get("local_filename")}
            best_local = choose_best_image_for_question(question, per_image_results, allowed_local_filenames=allowed)
        if best_local:
            # Only reorder if the chosen filename is actually present.
            if any(x.get("local_filename") == best_local for x in matched_images):
                matched_images.sort(key=lambda x: 0 if x.get("local_filename") == best_local else 1)
                matched_image_urls.sort(key=lambda u: 0 if best_local in (u or "") else 1)

    if per_image_results:
        lines = ["Per-image visual analysis:"]
        for r in per_image_results:
            lines.append(
                f"- Image ({r.get('filename') or r.get('local_filename')}): {r.get('analysis')}"
            )
        if matched_images:
            brand_terms = extract_brand_terms(question)
            if brand_terms:
                brand_summary = {m.get("local_filename"): (m.get("brand_hits") or []) for m in matched_images if m.get("local_filename")}
                lines.append("Brand evidence (vision+OCR):")
                for lf, hits in brand_summary.items():
                    lines.append(f"- {lf}: hits={hits}")
                # Include cached brand_tags if present
                tag_summary = {m.get("local_filename"): (m.get("brand_tags") or []) for m in matched_images if m.get("local_filename") and m.get("brand_tags")}
                if tag_summary:
                    lines.append("Brand tags (logo detection):")
                    for lf, tags in tag_summary.items():
                        lines.append(f"- {lf}: tags={tags}")
        context = context + "\n\n" + "\n".join(lines)
    system = (
        "You are a helpful AI assistant with access to the user's uploaded images and documents. "
        "Answer using ONLY the provided retrieved context and per-image visual analysis. "
        "Do not use outside knowledge. Do NOT list product models, prices, or claims that are not visible in the images or explicitly present in the retrieved context. "
        "If the user asks about a brand and the brand is not confirmed by visible evidence, say you cannot confirm the brand from these images. "
        "When the user asks to show an image, confirm it is displayed. "
        "Cite sources [file:page:para] when referencing retrieved chunks."
    )
    messages = get_history(sid) + [build_multimodal_user_message(question, context, matched_images[:6])]

    # For brand/logo "which image" questions, answer deterministically from best_local to avoid hallucinated filenames.
    ql = question.lower()
    brand_terms_for_q = extract_brand_terms(question)
    is_which_image = bool(re.search(r"\bwhich\b.*\bimage\b", ql)) or bool(re.search(r"\b(show|display)\b.*\bimage\b", ql))
    if brand_terms_for_q and is_which_image:
        if best_local:
            meta = images_collection.find_one(
                {"session_id": sid, "local_filename": Path(best_local).name},
                {"_id": 0, "filename": 1, "local_filename": 1},
            ) or {}
            shown_name = meta.get("filename") or Path(best_local).name
            answer = f"The image that matches {', '.join(brand_terms_for_q)} is **{shown_name}**. It is displayed below."
        else:
            answer = (
                f"I can’t confidently find a {', '.join(brand_terms_for_q)} image from what’s visible in your uploads. "
                "If you want, ask “show the image with the swoosh/logo” or upload a clearer logo shot."
            )
    else:
        try:
            answer = call_nvidia(system, messages)
        except ValueError as e:
            return jsonify(error=str(e)), 500
        except requests.HTTPError as e:
            return jsonify(error=f"NVIDIA API error: {e.response.text}"), 502
        except Exception as e:
            return jsonify(error=str(e)), 500

    store_history(sid, "user", question)
    store_history(sid, "assistant", answer)

    refs = []
    for item, _ in hits:
        label = chunk_label(item)
        if label not in refs:
            refs.append(label)
    source_info = "; ".join(refs)
    source = hits[0][0]["source"] if hits else ""
    generated_image = None
    if intent["generate_image"]:
        generated_image = generate_image_from_prompt(question, sid)
    should_show_matched_images = True

    if specific_image:
        top_image_url = specific_image["image_url"]
    else:
        # Always prefer the selected file itself (prevents falling back to unrelated last-uploaded images).
        top_image_url = resolve_uploaded_image_url(best_local)
        if not top_image_url:
            # If best_local isn't resolvable, fall back to the first matched URL.
            top_image_url = matched_image_urls[0] if matched_image_urls else None
    answer_with_note = answer + f"\n\n*(Specific image displayed: {specific_image['filename'] if specific_image else 'none'})*" if specific_image else answer
    return jsonify(
        answer=answer_with_note,
        context=[
            {
                "filename": item["filename"],
                "page": item["page"],
                "para": item["para"],
                "line": item["line"],
                "section": item.get("section", "document_text"),
                "source_kind": item.get("source_kind", "document"),
                "local_filename": item.get("local_filename"),
                "text": item["text"],
                "score": sc,
                "image_url": url_for("uploaded_file", filename=item.get("local_filename"))
                if item.get("source_kind") == "image" and item.get("local_filename")
                else None,
            }
            for item, sc in hits
        ],
        top_image_url=top_image_url,
        specific_image=specific_image,
        matched_image_urls=matched_image_urls if should_show_matched_images else [],
        matched_images=matched_images if should_show_matched_images else [],
        generated_image=generated_image,
        intent=intent,
        source=source,
        source_info=source_info,
    )


@app.route("/clear", methods=["POST"])
def clear():
    body = request.get_json(silent=True) or {}
    sid = body.get("session_id") or session.get("sid")
    gate = require_mongo_or_503()
    if gate is not None:
        return gate
    if sid:
        clear_session_data(sid)
    return jsonify(ok=True)


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    api_key = get_nvidia_api_key()
    env_key = os.environ.get("NVIDIA_API_KEY", "")

    print("\n  Checking NVIDIA API key sources...")
    print(f"    env var present: {'yes' if bool(env_key) else 'no'}")
    if api_key:
        source = 'environment variable' if env_key else '.env file'
        print(f"  NVIDIA API key detected from {source} (ends ...{api_key[-6:]})")
    else:
        print("\n  WARNING: NVIDIA_API_KEY is not set!")
        print("  PowerShell:  $env:NVIDIA_API_KEY='nvapi-xxxx'")
        print("  CMD:         set NVIDIA_API_KEY=nvapi-xxxx")
        print("  Or create a .env file with NVIDIA_API_KEY=\"nvapi-xxxx\"")
        print("  Checked for .env in current working directory and app folder hierarchy.")
    print(f"  Model: {MODEL}")
    print(f"  Firebase enabled: {'yes' if firebase_enabled else 'no'}")
    print("  RAG Assistant -> http://localhost:5000\n")
    app.run(debug=False, port=5000)
