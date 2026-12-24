"""
Hybrid Retrieval Pipeline for Indian Consumer App Reviews (PulseToPRD).

Combines:
1. BM25 Okapi lexical search (exact fee names, UPI error codes, app versions, Hinglish tokens)
2. Subword character (3-5) + word (1-2) TF-IDF cosine vector search (morphological variants, typos, code-mixed phrasing)
3. Reciprocal Rank Fusion (RRF, k=60) with metadata filtering and retrieval confidence gating for abstention.

Also exposes a standard English word-vector-only baseline (`retrieve_vector_only`) for benchmark comparison.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import Normalizer

# Common Hinglish consumer-complaint phrases mapped to semantic equivalents for query/doc expansion
HINGLISH_BRIDGES: Dict[str, str] = {
    "paisa kat gaya": "money deducted payment failed debit",
    "paise kat gaye": "money deducted payment failed debit",
    "nahi aaya": "not received missing delayed refund",
    "nhi aaya": "not received missing delayed refund",
    "wapas nahi": "refund not received",
    "faltu": "useless unfair hidden extra",
    "bakwas": "terrible broken worst",
    "bekar": "terrible broken useless",
    "loot": "overcharging unfair fee dark pattern",
    "dhokha": "deceptive dark pattern misleading",
    "wah kya": "sarcastic complaint slow broken",
    "kya mast": "sarcastic complaint broken",
    "shabash": "sarcastic complaint",
    "kamaal": "sarcastic complaint",
    "ghanta": "zero false promise failed",
    "chuna": "scam overcharged unfair fee",
    "zabardasti": "forced dark pattern",
    "atak gaya": "stuck frozen hang payment processing",
}

TOKEN_PATTERN = re.compile(r"[a-z0-9₹]+")


def normalize_for_index(text: str, apply_hinglish_bridge: bool = True) -> str:
    """Normalize currency markers and optionally append Hinglish semantic bridge tokens."""
    if not text:
        return ""
    lowered = text.lower()
    lowered = re.sub(r"(?:₹|rs\.?\s*|inr\s*)(\d+)", r"rs\1 rupee currency \1", lowered)
    lowered = re.sub(r"(\d+)\s*min(?:ute)?s?\b", r"\1min delivery_time \1 minutes", lowered)
    if apply_hinglish_bridge:
        expansions: List[str] = []
        for phrase, bridge in HINGLISH_BRIDGES.items():
            if phrase in lowered:
                expansions.append(bridge)
        if expansions:
            lowered = f"{lowered} {' '.join(expansions)}"
    return lowered


def tokenize_bm25(text: str) -> List[str]:
    """Tokenize normalized text for BM25 Okapi scoring."""
    return TOKEN_PATTERN.findall(text.lower())


@dataclass
class RetrievedChunk:
    review_id: str
    app_name: str
    platform: str
    rating: int
    date: str
    version: str
    review_text: str
    bm25_score: float
    vector_score: float
    rrf_score: float
    bm25_rank: int
    vector_rank: int
    relevance_tier: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BM25OkapiIndex:
    """Lightweight numpy BM25 Okapi implementation (zero external C/GPU dependencies)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_len: np.ndarray = np.array([], dtype=np.float64)
        self.avgdl: float = 1.0
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float64)
        self.doc_term_freqs: List[Dict[int, int]] = []
        self.n_docs: int = 0

    def fit(self, documents: Sequence[str]) -> "BM25OkapiIndex":
        self.n_docs = len(documents)
        if self.n_docs == 0:
            raise ValueError("Cannot fit BM25 index on empty corpus.")

        df_counts: Dict[int, int] = {}
        doc_lens: List[int] = []
        self.doc_term_freqs = []
        self.vocab = {}

        for doc in documents:
            tokens = tokenize_bm25(doc)
            doc_lens.append(len(tokens))
            tf_map: Dict[int, int] = {}
            for tok in tokens:
                tid = self.vocab.setdefault(tok, len(self.vocab))
                tf_map[tid] = tf_map.get(tid, 0) + 1
            for tid in tf_map:
                df_counts[tid] = df_counts.get(tid, 0) + 1
            self.doc_term_freqs.append(tf_map)

        self.doc_len = np.array(doc_lens, dtype=np.float64)
        self.avgdl = float(np.mean(self.doc_len)) if self.n_docs > 0 else 1.0

        vocab_size = len(self.vocab)
        self.idf = np.zeros(vocab_size, dtype=np.float64)
        for tid, df in df_counts.items():
            # Standard Robertson-Sparck Jones smoothed positive IDF
            self.idf[tid] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
        return self

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float64)
        q_tokens = tokenize_bm25(query)
        if not q_tokens or self.n_docs == 0:
            return scores

        q_tids = [self.vocab[t] for t in dict.fromkeys(q_tokens) if t in self.vocab]
        if not q_tids:
            return scores

        norm_factors = self.k1 * (1.0 - self.b + self.b * (self.doc_len / max(self.avgdl, 1e-9)))
        for doc_idx, tf_map in enumerate(self.doc_term_freqs):
            dl_norm = norm_factors[doc_idx]
            doc_score = 0.0
            for tid in q_tids:
                tf = tf_map.get(tid, 0)
                if tf > 0:
                    doc_score += self.idf[tid] * (tf * (self.k1 + 1.0)) / (tf + dl_norm)
            scores[doc_idx] = doc_score
        return scores


class HybridRetriever:
    """
    Hybrid BM25 + Word/Char-Ngram Vector Retriever with Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        reviews_df: pd.DataFrame,
        rrf_k: int = 60,
        bm25_weight: float = 0.55,
        vector_weight: float = 0.45,
    ) -> None:
        required_cols = {"review_id", "app_name", "platform", "rating", "date", "review_text"}
        missing = required_cols - set(reviews_df.columns)
        if missing:
            raise ValueError(f"Corpus DataFrame missing required columns: {sorted(missing)}")

        self.df = reviews_df.copy().reset_index(drop=True)
        if "version" not in self.df.columns:
            self.df["version"] = "unknown"
        self.df["rating"] = pd.to_numeric(self.df["rating"], errors="coerce").fillna(3).astype(int)
        self.df["review_text"] = self.df["review_text"].astype(str)

        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

        # Augmented text for Hybrid RRF index
        self.indexed_texts: List[str] = [
            normalize_for_index( f"{row.app_name} {row.platform} {row.review_text}", apply_hinglish_bridge=True)
            for row in self.df.itertuples(index=False)
        ]

        # 1. BM25 Okapi Lexical Index
        self.bm25 = BM25OkapiIndex(k1=1.5, b=0.75).fit(self.indexed_texts)

        # 2. Hybrid Subword + Word N-Gram Vector Index
        self.hybrid_vectorizer = FeatureUnion(
            [
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=12000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2 if len(self.df) >= 10 else 1,
                        max_features=18000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        raw_hybrid_mat = self.hybrid_vectorizer.fit_transform(self.indexed_texts)
        self.normalizer = Normalizer(norm="l2")
        self.hybrid_matrix = self.normalizer.fit_transform(raw_hybrid_mat)

        # 3. Baseline Vector-Only Index (standard unaugmented English word TF-IDF cosine)
        raw_texts = [
            f"{row.app_name} {row.review_text}" for row in self.df.itertuples(index=False)
        ]
        self.baseline_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            min_df=1,
            max_features=10000,
            sublinear_tf=True,
        )
        self.baseline_matrix = self.baseline_vectorizer.fit_transform(raw_texts)

    @classmethod
    def from_csv(cls, csv_path: str | Path, **kwargs: Any) -> "HybridRetriever":
        df = pd.read_csv(csv_path)
        return cls(df, **kwargs)

    def _apply_filters(
        self,
        app_filter: Optional[Sequence[str]] = None,
        platform_filter: Optional[Sequence[str]] = None,
        max_rating: Optional[int] = None,
    ) -> np.ndarray:
        mask = np.ones(len(self.df), dtype=bool)
        if app_filter:
            allowed_apps = {a.lower() for a in app_filter}
            mask &= self.df["app_name"].str.lower().isin(allowed_apps).to_numpy()
        if platform_filter:
            allowed_plats = [p.lower() for p in platform_filter]
            mask &= (
                self.df["platform"]
                .str.lower()
                .apply(lambda x: any(ap in x for ap in allowed_plats))
                .to_numpy()
            )
        if max_rating is not None:
            mask &= (self.df["rating"] <= int(max_rating)).to_numpy()
        return mask

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 10,
        app_filter: Optional[Sequence[str]] = None,
        platform_filter: Optional[Sequence[str]] = None,
        max_rating: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Run BM25 + Subword/Word Vector retrieval fused with Reciprocal Rank Fusion (RRF)."""
        mask = self._apply_filters(app_filter, platform_filter, max_rating)
        candidate_indices = np.flatnonzero(mask)
        if len(candidate_indices) == 0:
            return []

        norm_query = normalize_for_index(query, apply_hinglish_bridge=True)
        bm25_all = self.bm25.score(norm_query)
        q_vec = self.normalizer.transform(self.hybrid_vectorizer.transform([norm_query]))
        vec_all = linear_kernel(q_vec, self.hybrid_matrix).ravel()

        bm25_sub = bm25_all[candidate_indices]
        vec_sub = vec_all[candidate_indices]

        # Compute 1-based ranks among candidates (ties broken deterministically by score desc)
        bm25_order = np.argsort(-bm25_sub, kind="mergesort")
        vec_order = np.argsort(-vec_sub, kind="mergesort")

        bm25_ranks = np.empty(len(candidate_indices), dtype=np.int32)
        vec_ranks = np.empty(len(candidate_indices), dtype=np.int32)
        bm25_ranks[bm25_order] = np.arange(1, len(candidate_indices) + 1)
        vec_ranks[vec_order] = np.arange(1, len(candidate_indices) + 1)

        # Zero-signal penalty: if a document has 0 score in a modality, assign bottom rank
        zero_bm25 = bm25_sub <= 1e-9
        zero_vec = vec_sub <= 1e-9
        rrf_bm25 = np.where(zero_bm25, 0.0, self.bm25_weight / (self.rrf_k + bm25_ranks))
        rrf_vec = np.where(zero_vec, 0.0, self.vector_weight / (self.rrf_k + vec_ranks))
        rrf_scores = rrf_bm25 + rrf_vec

        top_local = np.argsort(-rrf_scores, kind="mergesort")[:top_k]
        results: List[RetrievedChunk] = []
        for loc_idx in top_local:
            rrf_val = float(rrf_scores[loc_idx])
            b_val = float(bm25_sub[loc_idx])
            v_val = float(vec_sub[loc_idx])
            if rrf_val <= 0.0 and b_val <= 0.0 and v_val <= 0.0:
                continue

            if b_val >= 3.5 or v_val >= 0.22:
                tier = "high"
            elif b_val >= 1.5 or v_val >= 0.11:
                tier = "medium"
            else:
                tier = "low"

            row = self.df.iloc[int(candidate_indices[loc_idx])]
            results.append(
                RetrievedChunk(
                    review_id=str(row["review_id"]),
                    app_name=str(row["app_name"]),
                    platform=str(row["platform"]),
                    rating=int(row["rating"]),
                    date=str(row["date"]),
                    version=str(row.get("version", "unknown")),
                    review_text=str(row["review_text"]),
                    bm25_score=round(b_val, 4),
                    vector_score=round(v_val, 4),
                    rrf_score=round(rrf_val, 6),
                    bm25_rank=int(bm25_ranks[loc_idx]),
                    vector_rank=int(vec_ranks[loc_idx]),
                    relevance_tier=tier,
                )
            )
        return results

    def retrieve_vector_only(
        self,
        query: str,
        top_k: int = 10,
        app_filter: Optional[Sequence[str]] = None,
        platform_filter: Optional[Sequence[str]] = None,
        max_rating: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Standard unaugmented English word-vector-only retrieval (Baseline architecture)."""
        mask = self._apply_filters(app_filter, platform_filter, max_rating)
        candidate_indices = np.flatnonzero(mask)
        if len(candidate_indices) == 0:
            return []

        q_vec = self.baseline_vectorizer.transform([query])
        vec_all = linear_kernel(q_vec, self.baseline_matrix).ravel()
        vec_sub = vec_all[candidate_indices]

        vec_order = np.argsort(-vec_sub, kind="mergesort")[:top_k]
        results: List[RetrievedChunk] = []
        for rank_idx, loc_idx in enumerate(vec_order, start=1):
            v_val = float(vec_sub[loc_idx])
            if v_val <= 1e-9:
                continue
            tier = "high" if v_val >= 0.25 else ("medium" if v_val >= 0.12 else "low")
            row = self.df.iloc[int(candidate_indices[loc_idx])]
            results.append(
                RetrievedChunk(
                    review_id=str(row["review_id"]),
                    app_name=str(row["app_name"]),
                    platform=str(row["platform"]),
                    rating=int(row["rating"]),
                    date=str(row["date"]),
                    version=str(row.get("version", "unknown")),
                    review_text=str(row["review_text"]),
                    bm25_score=0.0,
                    vector_score=round(v_val, 4),
                    rrf_score=round(1.0 / (self.rrf_k + rank_idx), 6),
                    bm25_rank=0,
                    vector_rank=rank_idx,
                    relevance_tier=tier,
                )
            )
        return results

    @staticmethod
    def has_sufficient_evidence(
        chunks: Sequence[RetrievedChunk],
        query: str = "",
        min_high_or_med: int = 1,
    ) -> Tuple[bool, str]:
        """
        Deterministic pre-LLM evidence gate for clean abstention on out-of-corpus queries.
        Checks both retrieval tier strength and non-stopword lexical/concept anchor coverage.
        """
        if not chunks:
            return False, "No matching reviews retrieved from corpus."

        strong_chunks = [c for c in chunks if c.relevance_tier in ("high", "medium")]
        if len(strong_chunks) < min_high_or_med:
            return False, "All retrieved chunks scored below minimum BM25/Vector relevance threshold."

        # Check specific domain-noun anchor overlap for out-of-corpus feature queries
        stopwords = {
            "what", "are", "the", "top", "users", "saying", "about", "in", "on", "for",
            "why", "how", "many", "bugs", "issues", "complaints", "reviews", "app", "apps",
            "indian", "india", "feature", "new", "after", "update", "recent", "give", "me",
            "summarize", "triage", "prd", "churn", "drivers", "problem", "problems", "with",
            "and", "or", "of", "to", "is", "there", "any", "report", "reported", "user",
            "zepto", "blinkit", "swiggy", "zomato", "phonepe", "splitwise",
        }
        q_norm = normalize_for_index(query, apply_hinglish_bridge=True)
        short_terms = {"fee", "upi", "otp", "gst", "emi", "ads", "pin"}
        q_terms = [t for t in tokenize_bm25(q_norm) if (len(t) >= 4 or t in short_terms) and t not in stopwords]
        if q_terms:
            combined_corpus_sample = " ".join(
                normalize_for_index(c.review_text, apply_hinglish_bridge=True) for c in chunks[:5]
            )
            tokens = set(tokenize_bm25(combined_corpus_sample))
            aliases = {"paid":"payment", "payments":"payment", "delivered":"delivery",
                       "refunded":"refund", "cancelled":"cancel", "canceled":"cancel"}
            tokens = {aliases.get(t,t) for t in tokens}
            anchors = {aliases.get(t,t) for t in q_terms}
            matched_terms = anchors & tokens
            # A single lexical overlap is unreliable even with a strong character match.
            if 3 <= len(anchors) <= 4 and len(matched_terms) < 2:
                return False, "Too few matching terms for this specific request."
            # If the query specifies concrete feature nouns and zero appear anywhere in top-5
            if len(matched_terms) == 0 and max(c.vector_score for c in chunks) < 0.24:
                return (
                    False,
                    f"Query feature anchors ({', '.join(q_terms[:4])}) absent from top retrieved reviews.",
                )

        return True, "Sufficient grounded evidence found."
