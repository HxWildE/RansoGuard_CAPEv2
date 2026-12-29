"""Train-only Pre-Attack Sensitive API Selection (TF-IDF difference + Mutual Information)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


def _identity_tokenizer(seq: Sequence[str]) -> list[str]:
    return [str(tok) for tok in seq]


def _normalize_scores(arr: np.ndarray) -> np.ndarray:
    max_val = float(np.max(arr)) if len(arr) else 0.0
    if max_val <= 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / max_val


@dataclass
class SensitiveAPISelector:
    """Selects discriminative APIs and builds integer vocab STRICTLY on the training fold.

    Combines normalized absolute class-mean TF-IDF difference and normalized Mutual
    Information (MI):
        score(api) = alpha * norm(|mean_tfidf_pos - mean_tfidf_neg|)
                   + (1 - alpha) * norm(MI(api_tfidf, y))

    Attributes:
        top_k: Maximum number of sensitive APIs retained in the vocabulary.
        min_df: Minimum training-document frequency for an API to be considered.
        alpha: Blend weight in [0, 1] favoring TF-IDF class contrast vs. MI.
        seed: Random seed passed to ``mutual_info_classif`` for exact determinism.
    """

    top_k: int = 256
    min_df: int = 2
    alpha: float = 0.5
    seed: int = 42

    selected_apis_: list[str] = field(default_factory=list, init=False)
    vocab_: dict[str, int] = field(default_factory=dict, init=False)
    scores_df_: pd.DataFrame | None = field(default=None, init=False)
    n_train_samples_: int = field(default=0, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def fit(
        self,
        train_seqs: Sequence[Sequence[str]],
        train_labels: Sequence[int],
    ) -> "SensitiveAPISelector":
        """Fit TF-IDF, Mutual Information, and vocabulary strictly on training data."""
        if len(train_seqs) != len(train_labels):
            raise ValueError("train_seqs and train_labels must have identical length.")
        if len(train_seqs) == 0:
            raise ValueError("Cannot fit SensitiveAPISelector on empty training data.")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}.")

        y = np.asarray(train_labels, dtype=np.int64)
        unique_classes = set(np.unique(y).tolist())
        if unique_classes != {0, 1}:
            raise ValueError(f"Training fold must contain both classes {{0, 1}}, got {unique_classes}.")

        vectorizer = TfidfVectorizer(
            tokenizer=_identity_tokenizer,
            preprocessor=None,
            token_pattern=None,
            lowercase=False,
            min_df=self.min_df,
            norm="l2",
            sublinear_tf=True,
        )
        X_tfidf = vectorizer.fit_transform(train_seqs)
        feature_names = np.asarray(vectorizer.get_feature_names_out(), dtype=object)

        pos_mask = y == 1
        neg_mask = y == 0
        mean_pos = np.asarray(X_tfidf[pos_mask].mean(axis=0)).ravel()
        mean_neg = np.asarray(X_tfidf[neg_mask].mean(axis=0)).ravel()
        tfidf_diff = mean_pos - mean_neg
        tfidf_abs_diff = np.abs(tfidf_diff)

        # Mutual information on binary API presence (more robust to length differences)
        X_bin = (X_tfidf > 0).astype(np.int8)
        mi_scores = mutual_info_classif(
            X_bin,
            y,
            discrete_features=True,
            random_state=self.seed,
        )

        # Document frequency per class for human auditing
        df_pos = np.asarray((X_tfidf[pos_mask] > 0).sum(axis=0)).ravel()
        df_neg = np.asarray((X_tfidf[neg_mask] > 0).sum(axis=0)).ravel()

        norm_tfidf = _normalize_scores(tfidf_abs_diff)
        norm_mi = _normalize_scores(mi_scores)
        combined = self.alpha * norm_tfidf + (1.0 - self.alpha) * norm_mi

        scores_df = pd.DataFrame(
            {
                "api": feature_names.astype(str),
                "combined_score": combined,
                "tfidf_abs_diff": tfidf_abs_diff,
                "tfidf_signed_diff": tfidf_diff,
                "mi_score": mi_scores,
                "mean_tfidf_pos": mean_pos,
                "mean_tfidf_neg": mean_neg,
                "df_pos": df_pos.astype(int),
                "df_neg": df_neg.astype(int),
                "df_total": (df_pos + df_neg).astype(int),
            }
        )
        # Deterministic sort: highest combined score, tie-break alphabetically
        scores_df = scores_df.sort_values(
            by=["combined_score", "api"], ascending=[False, True]
        ).reset_index(drop=True)

        k = min(self.top_k, len(scores_df))
        self.selected_apis_ = scores_df["api"].iloc[:k].tolist()
        self.vocab_ = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        for idx, api in enumerate(self.selected_apis_, start=2):
            self.vocab_[api] = idx

        self.scores_df_ = scores_df
        self.n_train_samples_ = len(y)
        self.is_fitted_ = True
        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError("SensitiveAPISelector must be fitted on training data first.")

    @property
    def vocab_size(self) -> int:
        self._check_fitted()
        return len(self.vocab_)

    def encode_sequence(
        self,
        seq: Sequence[str],
        max_len: int | None = None,
        drop_unselected: bool = False,
    ) -> list[int]:
        """Map an API string sequence to integer vocabulary IDs."""
        self._check_fitted()
        ids: list[int] = []
        for tok in seq:
            tok_id = self.vocab_.get(str(tok), UNK_ID)
            if drop_unselected and tok_id == UNK_ID:
                continue
            ids.append(tok_id)
            if max_len is not None and len(ids) >= max_len:
                break
        return ids

    def encode_batch(
        self,
        seqs: Iterable[Sequence[str]],
        max_len: int | None = None,
        drop_unselected: bool = False,
    ) -> list[list[int]]:
        """Encode a batch of API sequences using the train-only vocabulary."""
        return [
            self.encode_sequence(seq, max_len=max_len, drop_unselected=drop_unselected)
            for seq in seqs
        ]

    def get_top_apis(self, n: int = 25) -> pd.DataFrame:
        """Return the top-N ranked sensitive APIs with TF-IDF and MI audit stats."""
        self._check_fitted()
        assert self.scores_df_ is not None
        return self.scores_df_.head(n).copy()
