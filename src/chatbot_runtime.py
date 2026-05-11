from __future__ import annotations

from config import (
    BASELINE_MODEL_PATH,
    DATASET_PATH,
    HYBRID_MODEL_PATH,
    KEY_PATH,
    METRICS_PATH,
    QUALITATIVE_REVIEW_PATH,
    RANDOM_STATE,
    SPLIT_INFO_PATH,
    TEST_SIZE,
)
from src.data_loader import load_dataset, save_split_info, split_dataset
from src.evaluation import (
    evaluate_baseline_response_model,
    evaluate_hybrid_model,
    save_metrics,
    save_qualitative_review,
)
from src.models import BaselineResponseClassifier, HybridChatbotModel, PredictionResult
from src.text_to_speech import TextToSpeech
from src.utils import pretty_print_metrics, read_json


def train_models() -> None:
    print("Loading data...")
    dataset, key = load_dataset(DATASET_PATH, KEY_PATH)

    print("Splitting dataset...")
    train_df, test_df = split_dataset(
        dataset=dataset,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    save_split_info(train_df, test_df, SPLIT_INFO_PATH)

    print("Training baseline response classifier...")
    baseline_model = BaselineResponseClassifier().fit(train_df)
    baseline_model.save(BASELINE_MODEL_PATH)

    print("Training final hybrid chatbot model...")
    hybrid_model = HybridChatbotModel().fit(train_df, key)
    hybrid_model.save(HYBRID_MODEL_PATH)

    print("Evaluating models...")
    baseline_metrics = evaluate_baseline_response_model(baseline_model, test_df)
    hybrid_metrics, review_df = evaluate_hybrid_model(hybrid_model, test_df)

    metrics = {
        "baseline_direct_response_classifier": baseline_metrics,
        "hybrid_final_model": hybrid_metrics,
    }

    save_metrics(metrics, METRICS_PATH)
    save_qualitative_review(review_df, QUALITATIVE_REVIEW_PATH)

    print("\nTraining complete.")
    pretty_print_metrics(metrics["baseline_direct_response_classifier"])
    pretty_print_metrics(metrics["hybrid_final_model"])


def evaluate_saved_models() -> None:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            "No metrics file found. Run `python main.py train` first."
        )

    metrics = read_json(METRICS_PATH)
    print("Saved evaluation metrics:")
    pretty_print_metrics(metrics["baseline_direct_response_classifier"])
    pretty_print_metrics(metrics["hybrid_final_model"])


def load_or_train_model() -> HybridChatbotModel:
    if not HYBRID_MODEL_PATH.exists():
        print("No trained hybrid model found yet. Training now...")
        train_models()

    return HybridChatbotModel.load(HYBRID_MODEL_PATH)


def predict_once(text: str, update_history: bool = False) -> PredictionResult:
    model = load_or_train_model()
    return model.predict(text, update_history=update_history)


def print_prediction(result: PredictionResult) -> None:
    print("\nPrediction")
    print("----------")
    print(f"Input text: {result.input_text}")
    print(f"Category: {result.category}")
    print(f"Category confidence: {result.category_confidence:.4f}")
    print(f"Response ID: {result.response_id}")
    print(f"Response: {result.response}")
    print(f"Confidence: {result.confidence:.4f}")


def speak_with_existing_tts(text: str) -> None:
    tts = TextToSpeech()
    tts.speak(text)
