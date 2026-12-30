"""Hybrid retrieval: BM25 keywords, a dense index, rank fusion and an optional cross-encoder."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

DATA = Path(__file__).resolve().parent.parent / "data"

# Terms the reports abbreviate inconsistently. Expanding both sides lets either form match.
ALIASES = {
    r"\bgnpas?\b|gross npas?\b|gross non-\s?performing assets?": "gross npa gnpa",
    r"\bnnpas?\b|net npas?\b|net non-\s?performing assets?": "net npa nnpa",
    r"\bnii\b": "net interest income",
    r"\bnim\b": "net interest margin",
    r"\bpat\b|profit after tax|net profit": "profit after tax pat",
    r"\bcar\b|\bcrar\b|capital adequacy": "capital adequacy car",
    r"\broe\b": "return on equity",
    r"\broa\b|return on average assets": "return on assets",
    r"cost[- ]to[- ]income": "cost to income",
}
# The Rupee sign was extracted from the PDFs as a letter glued to the number: "H27,14,714.9".
RUPEE = re.compile(r"(?<![A-Za-z])[HKI`](?=\s?\d)")
YEAR = re.compile(r"(?:fy\s?)?(?:20)?(\d{2})\s?[-–/]\s?(?:20)?(\d{2})\b|fy\s?(?:20)?(\d{2})\b|march\s+(?:31,?\s+)?20(\d{2})", re.I)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", RUPEE.sub("₹", text)).strip()


def expand(text: str) -> str:
    text = text.lower()
    for pattern, full in ALIASES.items():
        if re.search(pattern, text):
            text += " " + full
    return text


@dataclass(frozen=True)
class Segment:
    id: str
    year: int  # financial year end: 25 means FY2024-25
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    segment: Segment
    score: float


def load_segments(folder: Path = DATA) -> list[Segment]:
    out = []
    for path in sorted(folder.glob("fy*.jsonl")):
        year = int(path.stem[2:])
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            out.append(Segment(f"{path.stem}:{n}", year, clean(row["title"]), clean(row["text"])))
    if not out:
        raise FileNotFoundError(f"No fy*.jsonl files in {folder}")
    return out


def years_in(question: str) -> set[int]:
    """Financial years a question names. 'FY2024-25', 'FY25' and 'March 2025' all give 25."""
    found = set()
    for start, end, fy, march in YEAR.findall(question):
        if start and int(end) == (int(start) + 1) % 100:
            found.add(int(end))
        elif fy or march:
            found.add(int(fy or march))
    return found


class Index:
    MODES = ("bm25", "dense", "hybrid")

    def __init__(self, segments: list[Segment], *, embedder: str | None = None, reranker: str | None = None):
        self.segments = segments
        self.position = {s.id: i for i, s in enumerate(segments)}
        self.years = np.array([s.year for s in segments])
        texts = [expand(f"{s.title} {s.text}") for s in segments]
        self._fit_bm25(texts)
        self._fit_dense(texts, embedder)
        self.cross = None
        if reranker:
            from sentence_transformers import CrossEncoder

            self.cross = CrossEncoder(reranker)

    def lead_in(self, segment: Segment, n: int = 4) -> str:
        """Text just before a segment. Shows which company a passage without a name is about."""
        i = self.position[segment.id]
        return " ".join(s.text for s in self.segments[max(0, i - n) : i + 1] if s.year == segment.year)

    def _fit_bm25(self, texts: list[str], k1: float = 1.2, b: float = 0.6) -> None:
        self.words = CountVectorizer(token_pattern=r"[a-z0-9]+(?:[.,]\d+)*", stop_words="english")
        tf = self.words.fit_transform(texts).astype(float).tocoo()
        n, length = len(texts), np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.col, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * length[tf.row] / length.mean())
        weights = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm)
        self.bm25 = sparse.csc_matrix((weights, (tf.row, tf.col)), shape=tf.shape)

    def _fit_dense(self, texts: list[str], embedder: str | None) -> None:
        if embedder:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(embedder)
            self.embed = lambda xs: model.encode(xs, normalize_embeddings=True)
        else:  # latent semantic analysis: small, offline and deterministic
            tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=2)
            x = tfidf.fit_transform(texts)
            svd = TruncatedSVD(min(200, min(x.shape) - 1), random_state=0).fit(x)
            self.embed = lambda xs: normalize(svd.transform(tfidf.transform(xs)))
        self.vectors = self.embed(texts)

    def search(self, question: str, k: int = 5, mode: str = "hybrid", use_year: bool = True) -> list[Hit]:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        q = expand(question)
        scores = {}
        if mode != "dense":
            scores["bm25"] = np.asarray(self.bm25 @ self.words.transform([q]).sign().T.toarray()).ravel()
        if mode != "bm25":
            scores["dense"] = self.vectors @ self.embed([q])[0]
        years = years_in(question) & set(self.years.tolist()) if use_year else set()
        allowed = np.isin(self.years, list(years)) if years else np.ones(len(self.segments), bool)

        fused = np.zeros(len(self.segments))
        for s in scores.values():  # reciprocal rank fusion
            s = np.where(allowed, s, -np.inf)
            order = np.argsort(-s, kind="stable")[:200]
            order = order[s[order] > 0]
            fused[order] += 1 / (60 + np.arange(1, len(order) + 1))
        best = np.argsort(-fused, kind="stable")[: max(k, 40) if self.cross else k]
        hits = [Hit(self.segments[i], float(fused[i])) for i in best if fused[i] > 0]
        if self.cross and hits:
            new = self.cross.predict([(question, h.segment.text) for h in hits])
            hits = sorted((Hit(h.segment, float(s)) for h, s in zip(hits, new, strict=True)), key=lambda h: -h.score)
        return hits[:k]
