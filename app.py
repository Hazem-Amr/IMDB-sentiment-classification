"""
IMDB Sentiment Analysis — Web App + API
========================================
• Single-review analysis  (POST /predict)
• Bulk CSV upload          (POST /upload)
• Beautiful web front-end  (GET  /)

Run:
    python -m uvicorn app:app --reload
"""

import os, re, csv, io, pickle
from typing import List

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── NLTK data ──────────────────────────────────────────────────────────────
for _res in ("stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{_res}")
    except LookupError:
        nltk.download(_res, quiet=True)

# ── Text cleaning (mirrors notebook) ──────────────────────────────────────
EMOJI_SENTIMENT = {
    "\U0001f600": "happy", "\U0001f603": "happy", "\U0001f604": "happy",
    "\U0001f601": "happy", "\U0001f606": "happy", "\U0001f923": "happy",
    "\U0001f602": "happy", "\U0001f642": "happy", "\U0001f60a": "happy",
    "\U0001f60d": "love",  "\U0001f970": "love",  "\U0001f618": "love",
    "\u2764\ufe0f": "love", "\U0001f495": "love",
    "\U0001f44d": "good",  "\U0001f44f": "good",
    "\U0001f525": "great", "\U0001f4af": "perfect", "\U0001f389": "celebration",
    "\U0001f622": "sad",   "\U0001f62d": "sad",
    "\U0001f61e": "sad",   "\U0001f614": "sad",
    "\U0001f620": "angry", "\U0001f621": "angry", "\U0001f92e": "disgusting",
    "\U0001f44e": "bad",   "\U0001f494": "heartbreak",
    "\U0001f612": "annoyed", "\U0001f644": "annoyed", "\U0001f624": "frustrated",
}
NEGATION_WORDS = {
    "not","no","never","neither","nobody","nothing","nowhere","nor",
    "cannot","can't","won't","don't","doesn't","didn't","isn't",
    "aren't","wasn't","weren't","wouldn't","shouldn't","couldn't",
    "hasn't","haven't","hadn't","mustn't",
}
STOP_WORDS = set(stopwords.words("english")) - NEGATION_WORDS
_lem = WordNetLemmatizer()


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    for emo, tok in EMOJI_SENTIMENT.items():
        text = text.replace(emo, f" {tok} ")
    text = text.lower()
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'s", "", text)
    text = re.sub(r"\b(not|no|never)\s+(\w+)", r"\1_\2", text)
    text = re.sub(r"[^a-z_\s]", " ", text)
    tokens = text.split()
    tokens = [_lem.lemmatize(t) for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


# ── Load model ─────────────────────────────────────────────────────────────
_BASE   = os.path.dirname(os.path.abspath(__file__))
_MODELS = os.path.join(_BASE, "saved_model")
_STATIC = os.path.join(_BASE, "static")

_mp = os.path.join(_MODELS, "sentiment_model.pkl")
_vp = os.path.join(_MODELS, "tfidf_vectorizer.pkl")
if not os.path.exists(_mp) or not os.path.exists(_vp):
    raise FileNotFoundError(f"Model files not found in {_MODELS}")

with open(_mp, "rb") as f:
    _model = pickle.load(f)
with open(_vp, "rb") as f:
    _vectorizer = pickle.load(f)


# ── Schemas ────────────────────────────────────────────────────────────────
class ReviewRequest(BaseModel):
    review: str = Field(..., min_length=1)

class SentimentResponse(BaseModel):
    review: str
    cleaned_review: str
    sentiment: str
    confidence: float

class ReviewDetail(BaseModel):
    review: str
    sentiment: str
    confidence: float

class UploadResponse(BaseModel):
    film_name: str
    total_reviews: int
    positive_count: int
    negative_count: int
    positive_pct: float
    negative_pct: float
    avg_positive_confidence: float
    avg_negative_confidence: float
    recommendation: str
    recommendation_reason: str
    reviews: List[ReviewDetail]

class HealthResponse(BaseModel):
    status: str
    model: str
    vectorizer: str


# ── Helpers ────────────────────────────────────────────────────────────────
def _predict_one(text: str):
    cleaned  = clean_text(text)
    feat     = _vectorizer.transform([cleaned])
    pred     = _model.predict(feat)[0]
    proba    = _model.predict_proba(feat)[0]
    label    = "positive" if pred == 1 else "negative"
    conf     = float(proba[pred])
    return label, round(conf, 4), cleaned


def _parse_reviews_from_file(raw: bytes) -> list[str]:
    """Accept CSV (with 'review' column) or plain-text (one review per line)."""
    text = raw.decode("utf-8", errors="replace")

    # Try CSV first
    try:
        reader = csv.DictReader(io.StringIO(text))
        fields = [f.strip().lower() for f in (reader.fieldnames or [])]
        col = None
        for candidate in ("review", "text", "comment", "reviews", "content"):
            if candidate in fields:
                col = reader.fieldnames[fields.index(candidate)]
                break
        if col:
            rows = [r[col].strip() for r in reader if r[col] and r[col].strip()]
            if rows:
                return rows
    except Exception:
        pass

    # Fallback: plain text, one review per line
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines


# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="IMDB Sentiment Analysis",
    version="2.0.0",
    description="Predict movie-review sentiment & get film recommendations.",
)

@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(os.path.join(_STATIC, "index.html"))

app.mount("/static", StaticFiles(directory=_STATIC), name="static")

@app.get("/health", response_model=HealthResponse, tags=["API"])
def health():
    return HealthResponse(status="ok", model=type(_model).__name__,
                          vectorizer=type(_vectorizer).__name__)

@app.post("/predict", response_model=SentimentResponse, tags=["API"])
def predict(body: ReviewRequest):
    try:
        label, conf, cleaned = _predict_one(body.review)
        return SentimentResponse(review=body.review, cleaned_review=cleaned,
                                 sentiment=label, confidence=conf)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/upload", response_model=UploadResponse, tags=["API"])
async def upload_reviews(
    file: UploadFile = File(...),
    film_name: str = Form("Untitled Film"),
):
    """
    Upload a CSV or text file of reviews for a film.

    **CSV** — must contain a column named `review`, `text`, `comment`,
    `reviews`, or `content`.

    **Plain text** — one review per line.

    Returns aggregate statistics and a watch / don't-watch recommendation.
    """
    raw = await file.read()
    reviews = _parse_reviews_from_file(raw)

    if not reviews:
        raise HTTPException(400, "No reviews found in the uploaded file. "
                                 "For CSV files, include a column named 'review'.")
    if len(reviews) > 5000:
        raise HTTPException(400, "Too many reviews (max 5 000).")

    results: list[ReviewDetail] = []
    pos_confs, neg_confs = [], []

    for r in reviews:
        label, conf, _ = _predict_one(r)
        results.append(ReviewDetail(review=r, sentiment=label, confidence=conf))
        if label == "positive":
            pos_confs.append(conf)
        else:
            neg_confs.append(conf)

    total = len(results)
    pos   = len(pos_confs)
    neg   = len(neg_confs)
    pos_pct = round(pos / total * 100, 1) if total else 0
    neg_pct = round(neg / total * 100, 1) if total else 0
    avg_pos = round(sum(pos_confs) / pos, 4) if pos else 0
    avg_neg = round(sum(neg_confs) / neg, 4) if neg else 0

    # Recommendation logic
    if pos_pct >= 70:
        rec    = "Highly Recommended"
        reason = f"{pos_pct}% of reviews are positive — this film is well-loved by audiences!"
    elif pos_pct >= 50:
        rec    = "Worth Watching"
        reason = f"{pos_pct}% positive reviews — mixed but leaning favorable."
    elif pos_pct >= 35:
        rec    = "Watch with Caution"
        reason = f"Only {pos_pct}% positive — opinions are divided on this one."
    else:
        rec    = "Not Recommended"
        reason = f"Only {pos_pct}% positive — the majority of viewers were disappointed."

    return UploadResponse(
        film_name=film_name.strip() or "Untitled Film",
        total_reviews=total,
        positive_count=pos,
        negative_count=neg,
        positive_pct=pos_pct,
        negative_pct=neg_pct,
        avg_positive_confidence=avg_pos,
        avg_negative_confidence=avg_neg,
        recommendation=rec,
        recommendation_reason=reason,
        reviews=results,
    )
