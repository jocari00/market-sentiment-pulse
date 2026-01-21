# Market Sentiment Pulse

A Streamlit-based financial sentiment analyzer using the ProsusAI/FinBERT model from Hugging Face.

## Description

Market Sentiment Pulse analyzes financial headlines and classifies them as **positive**, **negative**, or **neutral** using FinBERT, a BERT-based model fine-tuned specifically for financial text.

## Installation

1. Clone or navigate to the project directory:
   ```bash
   cd market-sentiment-pulse
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the Streamlit application:
```bash
streamlit run src/app.py
```

The app will open in your browser. Enter a financial headline and click "Predict Sentiment" to analyze it.

### Example Headlines

- **Positive**: "Apple reports record quarterly revenue, beating analyst expectations"
- **Negative**: "Stock plummets 20% after earnings miss and weak guidance"
- **Neutral**: "Company announces quarterly earnings call scheduled for next week"

## Model Information

This application uses [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert), a pre-trained NLP model for financial sentiment analysis. FinBERT is based on BERT and has been fine-tuned on financial news to understand domain-specific language.

**Note**: The first run will download the FinBERT model (~440MB). Subsequent runs use the cached model.

## Requirements

- Python 3.8+
- Works CPU-only (GPU will speed up inference but is not required)
