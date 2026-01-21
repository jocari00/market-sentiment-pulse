"""
FinBERT-based financial sentiment classifier.
Encapsulates all Hugging Face model operations.
"""

from transformers import pipeline


def load_finbert_model():
    """
    Load the ProsusAI/finbert model using HuggingFace pipeline.

    Returns:
        Pipeline: A sentiment-analysis pipeline configured with FinBERT.
    """
    return pipeline("sentiment-analysis", model="ProsusAI/finbert")


def predict_sentiment(model, headline: str) -> dict:
    """
    Predict sentiment for a financial headline.

    Args:
        model: The loaded FinBERT pipeline.
        headline: The financial headline text to analyze.

    Returns:
        dict: Contains 'label' (positive/negative/neutral) and 'confidence' (0-1 decimal).
    """
    result = model(headline)[0]
    return {
        "label": result["label"],
        "confidence": result["score"]
    }


def predict_sentiment_full(model, headline: str) -> dict:
    """
    Return all class probabilities for visualization.

    Args:
        model: The loaded FinBERT pipeline.
        headline: The financial headline text to analyze.

    Returns:
        dict: Contains 'label', 'confidence', and 'scores' with all class probabilities.
    """
    results = model(headline, top_k=3)  # Get all 3 classes
    scores = {r["label"]: r["score"] for r in results}
    top = max(results, key=lambda x: x["score"])
    return {
        "label": top["label"],
        "confidence": top["score"],
        "scores": scores  # {"positive": 0.7, "negative": 0.2, "neutral": 0.1}
    }
