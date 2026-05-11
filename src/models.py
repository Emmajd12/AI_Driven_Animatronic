from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

from config import (
    CATEGORY_BONUS,
    ENGAGEMENT_BONUS,
    MAX_FEATURES,
    NGRAM_RANGE,
    RECENT_RESPONSE_WINDOW,
    REPETITION_PENALTY,
    TOP_K_NEIGHBORS,
)
from src.preprocessing import TextPreprocessor


def _build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=False,
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        ngram_range=NGRAM_RANGE,
        max_features=MAX_FEATURES,
    )


@dataclass
class PredictionResult:
    input_text: str
    category: str
    category_confidence: float
    response_id: int
    response: str
    confidence: float


class BaselineResponseClassifier:
    """
    Baseline model:
    TF-IDF -> LinearSVC that directly predicts response_id.

    This is useful for comparison, but it is less flexible when new responses
    are added later.
    """

    def __init__(self) -> None:
        self.preprocessor = TextPreprocessor()
        self.vectorizer = _build_vectorizer()
        self.model = LinearSVC()

    def fit(self, train_df: pd.DataFrame) -> "BaselineResponseClassifier":
        processed_texts = [self.preprocessor.preprocess(text) for text in train_df["input_text"]]
        X = self.vectorizer.fit_transform(processed_texts)
        y = train_df["response_id"].astype(int)
        self.model.fit(X, y)
        return self

    def predict_response_id(self, text: str) -> int:
        processed_text = self.preprocessor.preprocess(text)
        X = self.vectorizer.transform([processed_text])
        prediction = self.model.predict(X)[0]
        return int(prediction)

    def save(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "BaselineResponseClassifier":
        return joblib.load(path)


class CategoryClassifier:
    """
    Category model:
    TF-IDF -> LinearSVC

    LinearSVC is lightweight and fast on CPU. It does not output true
    probabilities, so we convert decision scores into a softmax-based
    confidence estimate.
    """

    def __init__(self) -> None:
        self.preprocessor = TextPreprocessor()
        self.vectorizer = _build_vectorizer()
        self.model = LinearSVC()
        self.classes_: List[str] = []

    def fit(self, texts: List[str], labels: List[str]) -> "CategoryClassifier":
        processed_texts = [self.preprocessor.preprocess(text) for text in texts]
        X = self.vectorizer.fit_transform(processed_texts)
        self.model.fit(X, labels)
        self.classes_ = list(self.model.classes_)
        return self

    def predict(self, text: str) -> Dict[str, Any]:
        processed_text = self.preprocessor.preprocess(text)
        X = self.vectorizer.transform([processed_text])

        predicted_category = self.model.predict(X)[0]
        decision_scores = self.model.decision_function(X)

        if decision_scores.ndim == 1:
            decision_scores = np.column_stack([-decision_scores, decision_scores])

        pseudo_probabilities = softmax(decision_scores, axis=1)[0]

        return {
            "category": str(predicted_category),
            "category_confidence": float(np.max(pseudo_probabilities)),
            "probs": {
                str(self.classes_[i]): float(pseudo_probabilities[i])
                for i in range(len(self.classes_))
            },
        }


class ResponseSelector:
    """
    Final response selector:
    1. Find nearest training examples using cosine similarity over TF-IDF vectors
    2. Vote among the top-k examples
    3. Add a category bonus
    4. Penalize recently used responses
    5. Slightly reward engaging responses

    This behaves like a small memory-based retrieval system.
    """

    def __init__(
        self,
        k: int = TOP_K_NEIGHBORS,
        category_bonus: float = CATEGORY_BONUS,
        repetition_penalty: float = REPETITION_PENALTY,
        engagement_bonus: float = ENGAGEMENT_BONUS,
    ) -> None:
        self.preprocessor = TextPreprocessor()
        self.vectorizer = _build_vectorizer()
        self.k = k
        self.category_bonus = category_bonus
        self.repetition_penalty = repetition_penalty
        self.engagement_bonus = engagement_bonus

        self.train_df: Optional[pd.DataFrame] = None
        self.train_matrix = None
        self.response_lookup: Dict[int, str] = {}
        self.response_primary_category: Dict[int, str] = {}

    def fit(self, train_df: pd.DataFrame, key_df: pd.DataFrame) -> "ResponseSelector":
        self.train_df = train_df.copy().reset_index(drop=True)
        self.train_df["processed_text"] = self.train_df["input_text"].map(self.preprocessor.preprocess)

        self.train_matrix = self.vectorizer.fit_transform(self.train_df["processed_text"])
        self.response_lookup = {
            int(row["response_id"]): str(row["response"])
            for _, row in key_df.iterrows()
        }

        response_category_table = pd.crosstab(
            self.train_df["response_id"],
            self.train_df["category"]
        )
        self.response_primary_category = {
            int(response_id): str(category)
            for response_id, category in response_category_table.idxmax(axis=1).to_dict().items()
        }

        return self

    def _engagement_score(self, response_text: str) -> float:
        score = 0.0
        lowered = response_text.lower()

        if "?" in response_text:
            score += self.engagement_bonus

        curiosity_phrases = [
            "keep going",
            "go on",
            "continue",
            "tell me",
            "what happened",
            "good part",
            "i am listening",
            "please continue",
        ]

        if any(phrase in lowered for phrase in curiosity_phrases):
            score += self.engagement_bonus

        return score

    def predict(
        self,
        text: str,
        category_info: Dict[str, Any],
        recent_response_ids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        if self.train_df is None or self.train_matrix is None:
            raise ValueError("ResponseSelector has not been fitted yet.")

        recent_response_ids = recent_response_ids or []
        processed_text = self.preprocessor.preprocess(text)
        x = self.vectorizer.transform([processed_text])

        similarities = cosine_similarity(x, self.train_matrix).ravel()
        top_indices = np.argsort(similarities)[::-1][:self.k]

        scores: Dict[int, float] = defaultdict(float)
        evidence: List[Dict[str, Any]] = []

        for idx in top_indices:
            matched_row = self.train_df.iloc[idx]
            matched_response_id = int(matched_row["response_id"])
            similarity_score = float(similarities[idx])

            scores[matched_response_id] += similarity_score
            evidence.append({
                "matched_text": str(matched_row["input_text"]),
                "matched_response_id": matched_response_id,
                "similarity": round(similarity_score, 4),
            })

        # Make sure every known response_id is considered
        for response_id in self.response_lookup:
            scores.setdefault(int(response_id), 0.0)

        category_probabilities = category_info.get("probs", {})

        for response_id in list(scores.keys()):
            primary_category = self.response_primary_category.get(response_id, "other")
            scores[response_id] += self.category_bonus * float(
                category_probabilities.get(primary_category, 0.0)
            )

            if response_id in recent_response_ids:
                scores[response_id] -= self.repetition_penalty

            scores[response_id] += self._engagement_score(
                self.response_lookup.get(response_id, "")
            )

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)

        top_scores = np.array([score for _, score in ranked[:5]], dtype=float)
        top_softmax = softmax(top_scores)
        confidence = float(top_softmax[0])

        best_response_id = int(ranked[0][0])

        return {
            "response_id": best_response_id,
            "response": self.response_lookup[best_response_id],
            "confidence": confidence,
            "ranking": [
                {"response_id": int(response_id), "score": float(score)}
                for response_id, score in ranked[:5]
            ],
            "evidence": evidence,
        }


class HybridChatbotModel:
    """
    Final selected architecture:
    Category classifier + retrieval-style response selector.
    """

    def __init__(self) -> None:
        self.category_classifier = CategoryClassifier()
        self.response_selector = ResponseSelector()
        self.turn_history: List[Dict[str, Any]] = []

    def fit(self, train_df: pd.DataFrame, key_df: pd.DataFrame) -> "HybridChatbotModel":
        self.category_classifier.fit(
            texts=list(train_df["input_text"]),
            labels=list(train_df["category"]),
        )
        self.response_selector.fit(train_df=train_df, key_df=key_df)
        return self

    def predict(
        self,
        text: str,
        update_history: bool = True,
        recent_window: int = RECENT_RESPONSE_WINDOW,
    ) -> PredictionResult:
        category_info = self.category_classifier.predict(text)
        recent_response_ids = [
            int(turn["response_id"])
            for turn in self.turn_history[-recent_window:]
        ]

        response_info = self.response_selector.predict(
            text=text,
            category_info=category_info,
            recent_response_ids=recent_response_ids,
        )

        result = PredictionResult(
            input_text=text,
            category=str(category_info["category"]),
            category_confidence=float(category_info["category_confidence"]),
            response_id=int(response_info["response_id"]),
            response=str(response_info["response"]),
            confidence=float(response_info["confidence"]),
        )

        if update_history:
            self.turn_history.append({
                "input_text": result.input_text,
                "response_id": result.response_id,
                "response": result.response,
            })

        return result

    def reset_history(self) -> None:
        self.turn_history = []

    def save(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "HybridChatbotModel":
        return joblib.load(path)
