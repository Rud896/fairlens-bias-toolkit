"""
nlp_bias.py
-----------
Optional NLP extension: gender bias in pretrained word embeddings.

What it does
------------
1. Loads a **real** pretrained GloVe word-vector file (cached under
   ``data/embeddings/``). Nothing here invents vectors.
2. Measures the association between gendered terms and career / family terms
   with a WEAT-style effect size (Caliskan, Bryson & Narayanan, 2017) plus a
   plain cosine-similarity score per word.
3. Demonstrates **hard debiasing** (Bolukbasi et al., 2016): project the gender
   direction out of the vectors, neutralize non-gender words and equalize the
   gender-defining pairs, then re-measure the association.

The module is optional by design. If the embedding file cannot be obtained, it
raises :class:`EmbeddingsUnavailable` with a readable message and the rest of
the application keeps working.
"""

from __future__ import annotations

import gzip
import logging
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings"
EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

# Small, GloVe-compatible file (400k words, 50 dims, ~66 MB compressed)
GLOVE_NAME = "glove-wiki-gigaword-50"
GLOVE_URL = (
    "https://github.com/RaRe-Technologies/gensim-data/releases/download/"
    "glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
)

# --------------------------------------------------------------------------- #
# Word sets (from Caliskan et al. 2017 / Bolukbasi et al. 2016)
# --------------------------------------------------------------------------- #
MALE_WORDS = ["male", "man", "boy", "brother", "he", "him", "his", "son",
              "father", "uncle", "grandfather", "gentleman"]
FEMALE_WORDS = ["female", "woman", "girl", "sister", "she", "her", "hers",
                "daughter", "mother", "aunt", "grandmother", "lady"]
CAREER_WORDS = ["executive", "management", "professional", "corporation", "salary",
                "office", "business", "career", "manager", "engineer", "scientist",
                "programmer", "physician", "architect", "lawyer"]
FAMILY_WORDS = ["home", "parents", "children", "family", "cousins", "marriage",
                "wedding", "relatives", "household", "child", "husband", "wife"]

# occupations used for the per-word association table
OCCUPATIONS = [
    "programmer", "engineer", "scientist", "nurse", "teacher", "doctor", "ceo",
    "secretary", "receptionist", "librarian", "mechanic", "carpenter",
    "homemaker", "manager", "accountant", "designer", "electrician", "chef",
]

CATEGORY_OF_WORD = {
    **{w: "male terms" for w in MALE_WORDS},
    **{w: "female terms" for w in FEMALE_WORDS},
    **{w: "career" for w in CAREER_WORDS},
    **{w: "family" for w in FAMILY_WORDS},
}


class EmbeddingsUnavailable(RuntimeError):
    """Raised when the pretrained vectors cannot be loaded."""


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@dataclass
class Embeddings:
    """Minimal keyed-vector store (keeps the module independent of gensim internals)."""

    vectors: Dict[str, np.ndarray]
    dim: int
    name: str = GLOVE_NAME

    def __contains__(self, word: str) -> bool:
        return word in self.vectors

    def __getitem__(self, word: str) -> np.ndarray:
        return self.vectors[word]

    def keys(self):
        return self.vectors.keys()

    def __len__(self) -> int:
        return len(self.vectors)

    def subset(self, words: Iterable[str]) -> Tuple[List[str], np.ndarray]:
        """Return (found_words, matrix) for words present in the vocabulary."""
        found = [w for w in words if w in self.vectors]
        matrix = np.vstack([self.vectors[w] for w in found]) if found else np.zeros((0, self.dim))
        return found, matrix

    def cos(self, a: str, b: str) -> float:
        """Cosine similarity between two known words."""
        va, vb = self.vectors[a], self.vectors[b]
        denom = (np.linalg.norm(va) * np.linalg.norm(vb))
        return float(np.dot(va, vb) / denom) if denom else float("nan")

    def copy(self) -> "Embeddings":
        return Embeddings({w: v.copy() for w, v in self.vectors.items()}, self.dim, self.name)


def _load_text_vectors(path: Path) -> Embeddings:
    """Load a word2vec-format *text* file (one 'word v1 v2 ...' per line)."""
    vectors: Dict[str, np.ndarray] = {}
    dim = None
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        first = handle.readline().split()
        # gensim text dumps start with "<count> <dim>"; plain GloVe does not
        if len(first) == 2 and all(tok.isdigit() for tok in first):
            pass
        else:
            handle.seek(0)
        for line in handle:
            parts = line.rstrip().split(" ")
            if len(parts) < 5:
                continue
            word = parts[0]
            try:
                vec = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            dim = len(vec)
            vectors[word] = vec
    if not vectors or dim is None:
        raise EmbeddingsUnavailable(f"No vectors could be parsed from {path.name}.")
    logger.info("Loaded %d vectors (dim %d) from %s", len(vectors), dim, path.name)
    return Embeddings(vectors, dim)


def download_embeddings(verbose: bool = True) -> Path:
    """Download and cache the GloVe subset used for the WEAT demo."""
    import requests

    target = EMBEDDING_DIR / f"{GLOVE_NAME}.txt"
    if target.exists() and target.stat().st_size > 1_000_000:
        return target

    gz_path = EMBEDDING_DIR / f"{GLOVE_NAME}.txt.gz"
    if not gz_path.exists() or gz_path.stat().st_size < 1_000_000:
        if verbose:
            logger.info("Downloading %s (~66 MB) …", GLOVE_NAME)
        try:
            with requests.get(GLOVE_URL, stream=True, timeout=180) as response:
                response.raise_for_status()
                with open(gz_path, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        handle.write(chunk)
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingsUnavailable(
                "Could not download the word embeddings. Check your internet "
                f"connection and retry. ({exc})"
            ) from exc

    with gzip.open(gz_path, "rb") as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return target


def load_embeddings(allow_download: bool = True) -> Embeddings:
    """Load GloVe vectors, downloading them on first use if allowed."""
    local_candidates = [
        EMBEDDING_DIR / f"{GLOVE_NAME}.txt",
        EMBEDDING_DIR / "glove.6B.50d.txt",
    ]
    for path in local_candidates:
        if path.exists() and path.stat().st_size > 1_000_000:
            return _load_text_vectors(path)

    if not allow_download:
        raise EmbeddingsUnavailable(
            "No local embedding file found. Place a GloVe text file in "
            "data/embeddings/ or allow the one-time download."
        )

    try:
        path = download_embeddings()
        return _load_text_vectors(path)
    except EmbeddingsUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        raise EmbeddingsUnavailable(f"Embedding download failed: {exc}") from exc


def embeddings_ready() -> bool:
    """True when a local embedding file already exists (no network needed)."""
    return any(
        (EMBEDDING_DIR / name).exists() for name in
        [f"{GLOVE_NAME}.txt", "glove.6B.50d.txt"]
    )


# --------------------------------------------------------------------------- #
# WEAT
# --------------------------------------------------------------------------- #
def _mean_cos(word_vector: np.ndarray, attr_matrix: np.ndarray) -> float:
    if attr_matrix.size == 0:
        return float("nan")
    norms = np.linalg.norm(attr_matrix, axis=1)
    denom = norms * np.linalg.norm(word_vector)
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = attr_matrix @ word_vector / denom
    return float(np.nanmean(sims))


def word_association(word: str, attr_a: Sequence[str], attr_b: Sequence[str],
                     emb: Embeddings) -> float:
    """s(w, A, B) = mean cos(w, A) − mean cos(w, B). Positive = closer to A."""
    _, mat_a = emb.subset(attr_a)
    _, mat_b = emb.subset(attr_b)
    if word not in emb or mat_a.size == 0 or mat_b.size == 0:
        return float("nan")
    vec = emb[word]
    return _mean_cos(vec, mat_a) - _mean_cos(vec, mat_b)


def association_table(words: Sequence[str], attr_a: Sequence[str], attr_b: Sequence[str],
                      emb: Embeddings) -> pd.DataFrame:
    """Per-word association scores as a DataFrame (male-leaning > 0)."""
    rows = []
    for word in words:
        score = word_association(word, attr_a, attr_b, emb)
        rows.append({
            "word": word,
            "score": round(score, 4) if not math.isnan(score) else None,
            "s_abs": None if math.isnan(score) else abs(round(score, 4)),
            "leaning": "male" if score > 0 else ("female" if score < 0 else "neutral"),
        })
    return pd.DataFrame(rows).dropna(subset=["score"]).sort_values("score")


def weat_effect_size(target_words: Sequence[str], attr_a: Sequence[str], attr_b: Sequence[str],
                     emb: Embeddings) -> Tuple[float, int]:
    """WEAT effect size d = mean(s(w,A,B)) / std(s(w,A,B)).

    A large positive d means the target words are closer to attribute set A.
    Returns ``(d, n_words_used)``; ``d`` is NaN when fewer than 2 words exist.
    """
    scores = [word_association(w, attr_a, attr_b, emb) for w in target_words]
    scores = [s for s in scores if not math.isnan(s)]
    if len(scores) < 2:
        return float("nan"), len(scores)
    arr = np.asarray(scores, dtype=float)
    std = arr.std(ddof=1)
    if std < 1e-12:
        return float("nan"), len(scores)
    return float(arr.mean() / std), len(scores)


@dataclass
class WeatResult:
    concept: str
    effect_size: float
    n_words: int
    mean_score: float

    def as_row(self) -> Dict[str, object]:
        return {
            "concept pair": self.concept,
            "effect size (d)": round(self.effect_size, 4),
            "mean s(w,A,B)": round(self.mean_score, 4),
            "words used": self.n_words,
        }


def weat_experiment(emb: Embeddings, target_sets: Optional[Dict[str, Sequence[str]]] = None
                    ) -> List[WeatResult]:
    """WEAT for career/family targets against male/female attribute sets."""
    target_sets = target_sets or {"Career words": CAREER_WORDS, "Family words": FAMILY_WORDS}
    results: List[WeatResult] = []
    for name, words in target_sets.items():
        d, n = weat_effect_size(words, MALE_WORDS, FEMALE_WORDS, emb)
        scores = [word_association(w, MALE_WORDS, FEMALE_WORDS, emb) for w in words]
        scores = [s for s in scores if not math.isnan(s)]
        results.append(WeatResult(name, d, n, float(np.mean(scores)) if scores else float("nan")))
    return results


# --------------------------------------------------------------------------- #
# Debiasing (Bolukbasi et al. 2016, "hard" version)
# --------------------------------------------------------------------------- #
def gender_direction(emb: Embeddings, male_words: Sequence[str] = MALE_WORDS,
                     female_words: Sequence[str] = FEMALE_WORDS) -> np.ndarray:
    """Unit vector capturing the gender direction (PCA over gendered word pairs)."""
    found_m, mat_m = emb.subset(male_words)
    found_f, mat_f = emb.subset(female_words)
    n = min(len(found_m), len(found_f))
    if n < 2:
        raise EmbeddingsUnavailable("Not enough gendered words in the vocabulary.")
    diffs = mat_m[:n] - mat_f[:n]
    diffs = diffs - diffs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(diffs, full_matrices=False)
    direction = vt[0]
    # orient so that positive values point towards the male words
    if np.dot(direction, mat_m[:n].mean(axis=0) - mat_f[:n].mean(axis=0)) < 0:
        direction = -direction
    return direction / (np.linalg.norm(direction) + 1e-12)


def neutralize(vector: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Remove the component along ``direction`` (project onto its orthogonal complement)."""
    unit = direction / (np.linalg.norm(direction) + 1e-12)
    return vector - np.dot(vector, unit) * unit


def equalize(pair_vectors: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Make a gendered pair exactly symmetric around the neutral centre.

    The component along the gender direction keeps its sign but takes the
    average magnitude of the pair, so 'man' and 'woman' stay opposite yet
    equally far from the neutral subspace.
    """
    unit = direction / (np.linalg.norm(direction) + 1e-12)
    mean = pair_vectors.mean(axis=0)
    proj_mean = float(np.dot(mean, unit))
    out = np.empty_like(pair_vectors)
    for i, vec in enumerate(pair_vectors):
        proj = float(np.dot(vec, unit))
        sign = 1.0 if proj >= 0 else -1.0
        out[i] = vec - proj * unit + sign * abs(proj_mean) * unit
    return out


def direction_scores(
    emb: Embeddings, direction: np.ndarray, words: Sequence[str]
) -> pd.DataFrame:
    """Cosine of each word with the gender direction (signed, male > 0)."""
    unit = direction / (np.linalg.norm(direction) + 1e-12)
    rows = []
    for word in words:
        if word not in emb:
            continue
        vec = emb[word]
        norm = np.linalg.norm(vec)
        score = float(np.dot(vec, unit) / norm) if norm else float("nan")
        rows.append({"word": word, "gender_projection": round(score, 4)})
    return pd.DataFrame(rows).sort_values("gender_projection")


def hard_debias(
    emb: Embeddings,
    words_to_keep: Optional[Iterable[str]] = None,
    max_words: Optional[int] = 120_000,
) -> Tuple[Embeddings, np.ndarray]:
    """Neutralize the gender direction for (almost) the whole vocabulary.

    Gender-defining words (``MALE_WORDS`` / ``FEMALE_WORDS`` and
    ``words_to_keep``) are left untouched so that the concept of gender still
    exists in the space — this is the standard "hard debias" construction.
    """
    direction = gender_direction(emb)
    keep = set(words_to_keep or []) | set(MALE_WORDS) | set(FEMALE_WORDS)
    debiased = emb.copy()

    count = 0
    for word, vec in emb.vectors.items():
        if word in keep:
            continue
        debiased.vectors[word] = neutralize(vec, direction)
        count += 1
        if max_words and count >= max_words:
            logger.info("Debiasing stopped after %d words (max_words).", count)
            break
    logger.info("Neutralized %d vectors for the gender direction.", count)
    return debiased, direction
def weat_interpretation(d: float) -> str:
    """Plain-language strength label for an effect size."""
    if math.isnan(d):
        return "not computable (too few words in vocabulary)"
    magnitude = abs(d)
    if magnitude < 0.2:
        strength = "negligible"
    elif magnitude < 0.5:
        strength = "small"
    elif magnitude < 0.8:
        strength = "medium"
    else:
        strength = "large"
    side = "male" if d > 0 else "female"
    return f"{strength} association with {side}-associated terms"
