"""Baseline model: TF-IDF API 1-3 n-grams + XGBoost classifier (fit strictly on train fold)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier


def _identity_tokenizer(seq: Sequence[str]) -> list[str]:
    return [str(tok) for tok in seq]


@dataclass
class XGBNgramBaseline:
    """Bag-of-n-grams baseline proving whether full sequence order beats local n-grams."""

    ngram_range: tuple[int, int] = (1, 3)
    max_features: int = 5000
    min_df: int = 2
    n_estimators: int = 300
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    tree_method: str = "hist"
    device: str = "auto"
    n_jobs: int = 4
    seed: int = 42

    vectorizer_: TfidfVectorizer | None = field(default=None, init=False)
    model_: XGBClassifier | None = field(default=None, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def _resolve_xgb_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def fit(
        self,
        train_seqs: Sequence[Sequence[str]],
        train_labels: Sequence[int],
    ) -> "XGBNgramBaseline":
        """Fit TF-IDF n-gram vectorizer and XGBoost strictly on the training fold."""
        y = np.asarray(train_labels, dtype=np.int64)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Training fold must contain both classes 0 and 1.")

        self.vectorizer_ = TfidfVectorizer(
            tokenizer=_identity_tokenizer,
            preprocessor=None,
            token_pattern=None,
            lowercase=False,
            ngram_range=tuple(self.ngram_range),
            max_features=self.max_features,
            min_df=self.min_df,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        X_train = self.vectorizer_.fit_transform(train_seqs)

        scale_pos_weight = float(n_neg / n_pos)
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            tree_method=self.tree_method,
            device=self._resolve_xgb_device(),
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=self.seed,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X_train, y)
        self.is_fitted_ = True
        return self

    def predict_proba(self, seqs: Sequence[Sequence[str]]) -> np.ndarray:
        """Return positive-class probability estimates of shape ``(N,)``."""
        if not self.is_fitted_ or self.vectorizer_ is None or self.model_ is None:
            raise RuntimeError("XGBNgramBaseline must be fitted before predict_proba.")
        X = self.vectorizer_.transform(seqs)
        return self.model_.predict_proba(X)[:, 1].astype(np.float64)
