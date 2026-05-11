from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.models import BaselineResponseClassifier, HybridChatbotModel


def _compute_summary_metrics(y_true: List[Any], y_pred: List[Any]) -> Dict[str, float]:
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(precision_weighted),
        "weighted_recall": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
    }


def evaluate_baseline_response_model(
    model: BaselineResponseClassifier,
    test_df: pd.DataFrame,
) -> Dict[str, Any]:
    y_true = test_df["response_id"].astype(int).tolist()
    y_pred = [model.predict_response_id(text) for text in test_df["input_text"]]

    return _compute_summary_metrics(y_true, y_pred)


def evaluate_hybrid_model(
    model: HybridChatbotModel,
    test_df: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    # Category evaluation
    true_categories = test_df["category"].astype(str).tolist()
    predicted_categories: List[str] = []

    # Response evaluation
    true_responses = test_df["response_id"].astype(int).tolist()
    predicted_responses: List[int] = []
    top3_hits = 0

    review_rows: List[Dict[str, Any]] = []

    for _, row in test_df.iterrows():
        text = str(row["input_text"])
        category_info = model.category_classifier.predict(text)
        predicted_categories.append(str(category_info["category"]))

        response_info = model.response_selector.predict(
            text=text,
            category_info=category_info,
            recent_response_ids=[],
        )

        predicted_response_id = int(response_info["response_id"])
        predicted_responses.append(predicted_response_id)

        top3_ids = [item["response_id"] for item in response_info["ranking"][:3]]
        if int(row["response_id"]) in top3_ids:
            top3_hits += 1

        review_rows.append({
            "input_text": text,
            "true_category": str(row["category"]),
            "predicted_category": str(category_info["category"]),
            "true_response_id": int(row["response_id"]),
            "predicted_response_id": predicted_response_id,
            "predicted_response": str(response_info["response"]),
            "category_confidence": round(float(category_info["category_confidence"]), 4),
            "response_confidence": round(float(response_info["confidence"]), 4),
        })

    category_metrics = _compute_summary_metrics(true_categories, predicted_categories)
    response_metrics = _compute_summary_metrics(true_responses, predicted_responses)
    response_metrics["top_3_accuracy"] = float(top3_hits / len(test_df))

    review_df = pd.DataFrame(review_rows)

    return {
        "category_model": category_metrics,
        "response_model": response_metrics,
    }, review_df


def save_metrics(metrics: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def save_qualitative_review(review_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    review_df.to_csv(output_path, index=False)
