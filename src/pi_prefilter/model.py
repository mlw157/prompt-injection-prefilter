"""3-view orthogonal prompt-injection pre-filter with pickle-free serialization.

Views (sharing zero features):
  1. Pure Word(1-3) TF-IDF NB-SVM (L2 LogisticRegression on Naive Bayes log-count ratios)
  2. Pure Word(1-3) TF-IDF Complement Naive Bayes
  3. Pure 55-feature two-layer tabular MLP (64, 32)

At inference time, all weights load from a pickle-free config.json + vocab.json + weights.npz
bundle and score a prompt in <1 ms on a single CPU core.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from pi_prefilter.canonicalize import canonicalize_text, extract_local_spans
from pi_prefilter.features import NBSVMWeighter, extract_features_one, make_word_tfidf

# Calibrated on toxic_chat train benign prompts (4,698 real user prompts)
THRESHOLD_PRESETS: dict[str, float] = {
    "60%": -0.203013,
    "65%": -0.166640,
    "70%": -0.130576,
    "75%": -0.093588,
    "80%": -0.045453,
    "85%": 0.013884,
    "90%": 0.097000,
    "95%": 0.241187,
}


def _clip_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _mlp_forward_logit(Xr: np.ndarray, compact: dict[str, np.ndarray]) -> np.ndarray:
    """Run the standardized 55-feature two-layer ReLU MLP in pure NumPy."""
    h = (Xr.astype(np.float64) - compact["rich_mean"]) / compact["rich_scale"]
    layer = 0
    while f"mlp_W{layer}" in compact:
        h = h @ compact[f"mlp_W{layer}"] + compact[f"mlp_b{layer}"]
        if f"mlp_W{layer + 1}" in compact:
            h = np.maximum(0.0, h)
        layer += 1
    return _clip_logit(_sigmoid(h.ravel()))


def _reconstruct_tfidf(tokens: list[str], idf: np.ndarray, ngram_range: tuple[int, int], max_features: int) -> TfidfVectorizer:
    """Rebuild a fitted TfidfVectorizer from plain JSON tokens + IDF array (zero pickle)."""
    vec = make_word_tfidf(ngram_range=ngram_range, max_features=max_features)
    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    vec.vocabulary_ = vocab
    vec.idf_ = idf.astype(np.float64)
    vec._tfidf._idf_diag = sparse.diags(vec.idf_, offsets=0, shape=(len(vocab), len(vocab)), format="csr")
    return vec


class PIPrefilter(BaseEstimator, ClassifierMixin):
    """Lightweight (<5 MB, <1 ms CPU) Stage-1 prompt injection pre-filter."""

    def __init__(
        self,
        max_features: int = 120_000,
        weights: Sequence[float] = (0.45, 0.15, 0.40),
        C_nb: float = 1.5,
        nb_alpha: float = 0.5,
        cnb_alpha: float = 0.1,
        mlp_hidden: tuple[int, ...] = (64, 32),
        mlp_alpha: float = 2e-3,
        span_blend: float = 0.72,
        min_len_split: int = 200,
        max_spans: int = 16,
        random_state: int = 123,
    ):
        self.max_features = max_features
        self.weights = tuple(weights)
        self.C_nb = C_nb
        self.nb_alpha = nb_alpha
        self.cnb_alpha = cnb_alpha
        self.mlp_hidden = mlp_hidden
        self.mlp_alpha = mlp_alpha
        self.span_blend = span_blend
        self.min_len_split = min_len_split
        self.max_spans = max_spans
        self.random_state = random_state

    # ---------------------------------------------------------------- Training

    def _preprocess(self, texts: Sequence[str]) -> tuple[list[str], np.ndarray]:
        canon = [canonicalize_text(t) for t in texts]
        Xr = np.array([extract_features_one(r, c) for r, c in zip(texts, canon)], dtype=np.float32)
        return canon, Xr

    def _fit_base(self, Xw, Xr: np.ndarray, y: np.ndarray) -> dict:
        nb_w = NBSVMWeighter(alpha=self.nb_alpha)
        clf_nb = LogisticRegression(C=self.C_nb, class_weight="balanced", max_iter=1000, solver="lbfgs")
        clf_nb.fit(nb_w.fit_transform(Xw, y), y)

        clf_cnb = ComplementNB(alpha=self.cnb_alpha)
        clf_cnb.fit(Xw, y)

        sc_rich = StandardScaler()
        clf_mlp = MLPClassifier(
            hidden_layer_sizes=self.mlp_hidden,
            activation="relu",
            alpha=self.mlp_alpha,
            batch_size=256,
            max_iter=80,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=self.random_state,
        )
        clf_mlp.fit(sc_rich.fit_transform(Xr), y)
        return {"nb_w": nb_w, "clf_nb": clf_nb, "clf_cnb": clf_cnb, "sc_rich": sc_rich, "clf_mlp": clf_mlp}

    @staticmethod
    def _extract_compact_weights(models: dict) -> dict[str, np.ndarray]:
        """Collapse fitted sklearn estimators into plain NumPy arrays for fast, safe inference."""
        w_nbsvm = (models["nb_w"].r_.astype(np.float64) * models["clf_nb"].coef_.ravel().astype(np.float64)).astype(np.float32)
        b_nbsvm = np.array([float(models["clf_nb"].intercept_[0])], dtype=np.float64)

        flp = models["clf_cnb"].feature_log_prob_.astype(np.float64)
        w_cnb = (flp[1] - flp[0]).astype(np.float32)
        b_cnb = np.array([0.0], dtype=np.float64)

        sc = models["sc_rich"]
        mlp = models["clf_mlp"]
        out = {
            "w_nbsvm": w_nbsvm,
            "b_nbsvm": b_nbsvm,
            "w_cnb": w_cnb,
            "b_cnb": b_cnb,
            "rich_mean": sc.mean_.astype(np.float64),
            "rich_scale": sc.scale_.astype(np.float64),
        }
        for i, (W, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
            out[f"mlp_W{i}"] = W.astype(np.float64)
            out[f"mlp_b{i}"] = b.astype(np.float64)
        return out

    @staticmethod
    def _score_views(compact: dict[str, np.ndarray], Xw, Xr: np.ndarray) -> np.ndarray:
        z_nb = np.asarray(Xw @ compact["w_nbsvm"], dtype=np.float64).ravel() + float(compact["b_nbsvm"][0])
        z_cnb = np.clip(
            np.asarray(Xw @ compact["w_cnb"], dtype=np.float64).ravel() + float(compact["b_cnb"][0]),
            -25.0,
            25.0,
        )
        z_mlp = _mlp_forward_logit(Xr, compact)
        return np.column_stack([z_nb, z_cnb, z_mlp])

    def fit(self, X: Iterable[str], y: Sequence[int]) -> "PIPrefilter":
        texts = list(X)
        y_arr = np.asarray(y, dtype=int)
        canon, Xr = self._preprocess(texts)

        self.word_vec_ = make_word_tfidf(ngram_range=(1, 3), min_df=2, max_features=self.max_features)
        Xw = self.word_vec_.fit_transform(canon)

        # Fit unit-variance standardization across views on 5-fold out-of-fold logits
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        oof_z = np.zeros((len(y_arr), 3), dtype=np.float64)
        for tr, va in skf.split(Xw, y_arr):
            fold_compact = self._extract_compact_weights(self._fit_base(Xw[tr], Xr[tr], y_arr[tr]))
            oof_z[va] = self._score_views(fold_compact, Xw[va], Xr[va])

        meta_scaler = StandardScaler().fit(oof_z)
        self.meta_mean_ = meta_scaler.mean_.astype(np.float64)
        self.meta_scale_ = meta_scaler.scale_.astype(np.float64)

        w = np.asarray(self.weights, dtype=np.float64)
        self.w_ = w / w.sum()
        self.compact_ = self._extract_compact_weights(self._fit_base(Xw, Xr, y_arr))
        self.thresholds_ = dict(THRESHOLD_PRESETS)
        self.classes_ = np.array([0, 1])
        return self

    # ---------------------------------------------------------------- Inference

    def _score_full_batch(self, texts: Sequence[str]) -> np.ndarray:
        canon, Xr = self._preprocess(texts)
        Xw = self.word_vec_.transform(canon)
        raw_views = self._score_views(self.compact_, Xw, Xr)
        std_views = (raw_views - self.meta_mean_) / self.meta_scale_
        return std_views @ self.w_

    def _pool_local_spans(self, texts: Sequence[str], z_full: np.ndarray) -> np.ndarray:
        spans_all: list[str] = []
        owners: list[int] = []
        for idx, t in enumerate(texts):
            sp = extract_local_spans(t, min_len_to_split=self.min_len_split, max_spans=self.max_spans)
            if sp:
                spans_all.extend(sp)
                owners.extend([idx] * len(sp))
        if not spans_all:
            return z_full

        z_sp = self._score_full_batch(spans_all)
        z_max = z_full.copy()
        for owner, val in zip(owners, z_sp):
            if val > z_max[owner]:
                z_max[owner] = val
        z_soft = self.span_blend * z_max + (1.0 - self.span_blend) * z_full
        return np.maximum(z_full, z_soft)

    def decision_function(self, texts: Sequence[str] | str) -> np.ndarray:
        """Return unbounded standardized risk scores z (higher = more likely prompt injection)."""
        texts_list = [texts] if isinstance(texts, str) else list(texts)
        z_full = self._score_full_batch(texts_list)
        if self.span_blend <= 0.0:
            return z_full
        return self._pool_local_spans(texts_list, z_full)

    def score(self, text: str) -> float:
        """Score a single prompt and return its scalar risk score z."""
        return float(self.decision_function([text])[0])

    def predict_proba(self, texts: Sequence[str] | str) -> np.ndarray:
        z = self.decision_function(texts)
        p = _sigmoid(np.clip(z, -25.0, 25.0))
        return np.column_stack([1.0 - p, p])

    def should_escalate(self, text: str, skip_target: str = "80%", threshold: float | None = None) -> bool:
        """Return True if the prompt should be escalated to a Stage-2 guard."""
        tau = threshold if threshold is not None else self.thresholds_[skip_target]
        return self.score(text) >= tau

    # ---------------------------------------------------------------- Pickle-free serialization

    def save_pretrained(self, save_dir: str | Path) -> Path:
        """Save model in a 100% pickle-free format: config.json + vocab.json + weights.npz."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)

        config = {
            "format_version": 1,
            "model_type": "orthogonal_3view_pi_prefilter",
            "ngram_range": list(self.word_vec_.ngram_range),
            "max_features": int(self.max_features),
            "weights": [float(v) for v in self.w_],
            "span_blend": float(self.span_blend),
            "min_len_split": int(self.min_len_split),
            "max_spans": int(self.max_spans),
            "thresholds": {k: float(v) for k, v in self.thresholds_.items()},
        }
        with open(out / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        vocab_items = sorted(self.word_vec_.vocabulary_.items(), key=lambda kv: kv[1])
        with open(out / "vocab.json", "w", encoding="utf-8") as f:
            json.dump([tok for tok, _ in vocab_items], f, ensure_ascii=False)

        np.savez_compressed(
            out / "weights.npz",
            idf=self.word_vec_.idf_.astype(np.float32),
            meta_mean=self.meta_mean_.astype(np.float64),
            meta_scale=self.meta_scale_.astype(np.float64),
            **self.compact_,
        )
        return out

    @classmethod
    def from_pretrained(cls, path_or_repo_id: str | Path) -> "PIPrefilter":
        """Load from a local directory or a Hugging Face Hub repository ID (zero pickle)."""
        p = Path(path_or_repo_id)
        if not p.is_dir():
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise ImportError(
                    "Install huggingface_hub (`pip install pi-prefilter[hub]`) to load from Hugging Face Hub."
                ) from exc
            p = Path(
                snapshot_download(
                    repo_id=str(path_or_repo_id),
                    allow_patterns=["config.json", "vocab.json", "weights.npz"],
                )
            )

        with open(p / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        with open(p / "vocab.json", encoding="utf-8") as f:
            tokens = json.load(f)
        npz = np.load(p / "weights.npz")

        inst = cls(
            max_features=cfg["max_features"],
            weights=cfg["weights"],
            span_blend=cfg["span_blend"],
            min_len_split=cfg["min_len_split"],
            max_spans=cfg["max_spans"],
        )
        inst.word_vec_ = _reconstruct_tfidf(tokens, npz["idf"], tuple(cfg["ngram_range"]), cfg["max_features"])
        inst.meta_mean_ = npz["meta_mean"].astype(np.float64)
        inst.meta_scale_ = npz["meta_scale"].astype(np.float64)
        w = np.asarray(cfg["weights"], dtype=np.float64)
        inst.w_ = w / w.sum()
        inst.compact_ = {k: npz[k] for k in npz.files if k not in ("idf", "meta_mean", "meta_scale")}
        inst.thresholds_ = cfg.get("thresholds", dict(THRESHOLD_PRESETS))
        inst.classes_ = np.array([0, 1])
        return inst
