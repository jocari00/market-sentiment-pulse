"""
Market Sentiment Pulse - Streamlit Application
A financial sentiment analyzer using ProsusAI/FinBERT.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from classifier import load_finbert_model, predict_sentiment, predict_sentiment_full


# Semantic color coding
COLORS = {
    "positive": "#28a745",  # Bright Green
    "negative": "#dc3545",  # Crimson Red
    "neutral": "#6c757d"    # Steel Gray
}

# Word swaps for "What-If" headline modification
WORD_SWAPS = {
    # Negative -> Positive
    "fell": "soared", "drops": "rises", "loss": "gain", "decline": "growth",
    "slumps": "surges", "plunges": "jumps", "fails": "succeeds",
    "crashed": "rallied", "tumbled": "climbed", "sank": "rose",
    "weakened": "strengthened", "lost": "gained", "down": "up",
    "falling": "rising", "dropping": "climbing", "losing": "gaining",
    # Positive -> Negative
    "soared": "fell", "rises": "drops", "gain": "loss", "growth": "decline",
    "surges": "slumps", "jumps": "plunges", "succeeds": "fails",
    "rallied": "crashed", "climbed": "tumbled", "rose": "sank",
    "strengthened": "weakened", "gained": "lost", "up": "down",
    "rising": "falling", "climbing": "dropping", "gaining": "losing"
}


st.set_page_config(
    page_title="Market Sentiment Pulse",
    page_icon="📈",
    layout="centered"
)


@st.cache_resource
def get_model():
    """Load and cache the FinBERT model."""
    return load_finbert_model()


def get_color_styled_label(label: str, confidence: float) -> str:
    """Return HTML with color-coded sentiment label."""
    color = COLORS.get(label, COLORS["neutral"])
    return f'<span style="color: {color}; font-weight: bold; font-size: 1.5em;">{label.upper()}</span>'


def suggest_modification(headline: str) -> tuple[str, str]:
    """
    Suggest a modified headline by swapping sentiment-affecting words.
    Returns (modified_headline, swapped_word) or (None, None) if no swap found.
    """
    headline_lower = headline.lower()
    words = headline.split()

    for i, word in enumerate(words):
        word_lower = word.lower().strip(".,!?;:")
        if word_lower in WORD_SWAPS:
            new_word = WORD_SWAPS[word_lower]
            # Preserve original capitalization
            if word[0].isupper():
                new_word = new_word.capitalize()
            # Preserve punctuation
            for char in ".,!?;:":
                if word.endswith(char):
                    new_word += char
                    break
            words[i] = new_word
            return " ".join(words), word_lower

    return None, None


def create_donut_chart(scores: dict) -> go.Figure:
    """Create a donut chart for sentiment probabilities."""
    labels = list(scores.keys())
    values = list(scores.values())
    chart_colors = [COLORS.get(l, COLORS["neutral"]) for l in labels]

    fig = go.Figure(data=[go.Pie(
        labels=[l.capitalize() for l in labels],
        values=values,
        hole=0.5,
        marker_colors=chart_colors,
        textinfo="label+percent",
        textposition="outside"
    )])
    fig.update_layout(
        showlegend=False,
        margin=dict(t=20, b=20, l=20, r=20),
        height=300
    )
    return fig


def create_bar_chart(scores: dict) -> go.Figure:
    """Create a horizontal bar chart for probability breakdown."""
    sentiments = ["Positive", "Negative", "Neutral"]
    probabilities = [
        scores.get("positive", 0),
        scores.get("negative", 0),
        scores.get("neutral", 0)
    ]
    colors = [COLORS["positive"], COLORS["negative"], COLORS["neutral"]]

    fig = go.Figure(data=[go.Bar(
        x=probabilities,
        y=sentiments,
        orientation='h',
        marker_color=colors,
        text=[f"{p:.1%}" for p in probabilities],
        textposition='auto'
    )])
    fig.update_layout(
        margin=dict(t=20, b=20, l=20, r=20),
        height=300,
        xaxis_title="Probability",
        yaxis_title="",
        xaxis=dict(tickformat=".0%", range=[0, 1])
    )
    return fig


# Initialize session state for history
if "history" not in st.session_state:
    st.session_state.history = []


st.title("📈 Market Sentiment Pulse")
st.markdown("Analyze the sentiment of financial headlines using AI")

st.divider()

model = get_model()

# Sidebar mode selection
mode = st.sidebar.radio("Analysis Mode", ["Single Headline", "Batch Analysis"])

# Display analysis history in sidebar
st.sidebar.divider()
st.sidebar.subheader("Analysis History")
if st.session_state.history:
    for i, item in enumerate(st.session_state.history):
        color = COLORS.get(item['label'], COLORS['neutral'])
        st.sidebar.markdown(
            f"**{i+1}.** <span style='color: {color};'>{item['label'].upper()}</span> ({item['confidence']:.0%})",
            unsafe_allow_html=True
        )
        display_headline = item['headline'][:50] + "..." if len(item['headline']) > 50 else item['headline']
        st.sidebar.caption(display_headline)
else:
    st.sidebar.caption("No analyses yet. Enter a headline to get started.")

if mode == "Single Headline":
    # Single headline analysis
    headline = st.text_input(
        "Enter a financial headline:",
        placeholder="e.g., Apple reports record quarterly revenue, beating analyst expectations"
    )

    if st.button("Predict Sentiment", type="primary"):
        if headline.strip():
            with st.spinner("Analyzing sentiment..."):
                result = predict_sentiment_full(model, headline)

            # Store result in session state
            st.session_state.current_headline = headline
            st.session_state.current_result = result

            # Add to history (limit to 5 most recent)
            st.session_state.history.insert(0, {
                "headline": headline,
                "label": result["label"],
                "confidence": result["confidence"]
            })
            st.session_state.history = st.session_state.history[:5]

            # Clear any previous what-if comparison
            if "modified_headline" in st.session_state:
                del st.session_state.modified_headline
            if "modified_result" in st.session_state:
                del st.session_state.modified_result

            st.rerun()
        else:
            st.warning("Please enter a headline to analyze.")

    # Display results from session state (persists after rerun)
    if "current_result" in st.session_state and "current_headline" in st.session_state:
        result = st.session_state.current_result
        label = result["label"]
        confidence = result["confidence"]
        scores = result["scores"]

        st.subheader("Analysis Result")

        # Color-coded sentiment label
        st.markdown(get_color_styled_label(label, confidence), unsafe_allow_html=True)
        st.metric(label="Confidence", value=f"{confidence:.1%}")

        # Dashboard layout with columns
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Sentiment Distribution**")
            fig = create_donut_chart(scores)
            st.plotly_chart(fig, key="donut_chart")

        with col2:
            st.markdown("**Probability Breakdown**")
            bar_fig = create_bar_chart(scores)
            st.plotly_chart(bar_fig, key="bar_chart")

    # What-If Headline Tester (shown after prediction)
    if "current_headline" in st.session_state and "current_result" in st.session_state:
        st.divider()
        st.subheader("What-If Analysis")

        current = st.session_state.current_result
        current_headline = st.session_state.current_headline

        if st.button("Suggest Modification", type="secondary"):
            modified_headline, swapped_word = suggest_modification(current_headline)

            if modified_headline:
                with st.spinner("Analyzing modified headline..."):
                    modified_result = predict_sentiment_full(model, modified_headline)

                st.session_state.modified_headline = modified_headline
                st.session_state.modified_result = modified_result
                st.session_state.swapped_word = swapped_word
                st.rerun()
            else:
                st.info("No swappable words found in this headline. Try a different headline with sentiment-indicating words like 'fell', 'soared', 'loss', 'gain', etc.")

        # Display What-If comparison if available
        if "modified_headline" in st.session_state and "modified_result" in st.session_state:
            st.markdown("---")
            st.markdown("### What-If Comparison")

            modified = st.session_state.modified_result
            modified_headline = st.session_state.modified_headline
            swapped = st.session_state.swapped_word

            comp_col1, comp_col2 = st.columns(2)

            with comp_col1:
                st.markdown("**Original**")
                st.caption(current_headline)
                orig_color = COLORS.get(current['label'], COLORS['neutral'])
                st.markdown(
                    f"<span style='color: {orig_color}; font-weight: bold;'>{current['label'].upper()}</span> ({current['confidence']:.1%})",
                    unsafe_allow_html=True
                )

            with comp_col2:
                st.markdown("**Modified**")
                st.caption(modified_headline)
                mod_color = COLORS.get(modified['label'], COLORS['neutral'])
                st.markdown(
                    f"<span style='color: {mod_color}; font-weight: bold;'>{modified['label'].upper()}</span> ({modified['confidence']:.1%})",
                    unsafe_allow_html=True
                )

            if current['label'] != modified['label']:
                st.success(f"Swapping '{swapped}' changed the sentiment from {current['label'].upper()} to {modified['label'].upper()}!")
            else:
                st.info(f"The sentiment remained {current['label'].upper()} despite the word swap.")

else:
    # Batch analysis mode
    st.subheader("Batch Analysis")
    headlines_text = st.text_area(
        "Enter headlines (one per line):",
        placeholder="Apple reports record quarterly revenue\nOil prices surge amid supply concerns\nFed announces interest rate decision",
        height=150
    )

    if st.button("Analyze All", type="primary"):
        headlines = [h.strip() for h in headlines_text.split("\n") if h.strip()]

        if headlines:
            results = []
            progress_bar = st.progress(0)

            for i, headline in enumerate(headlines):
                result = predict_sentiment(model, headline)
                results.append({
                    "Headline": headline,
                    "Sentiment": result["label"].capitalize(),
                    "Confidence": f"{result['confidence']:.1%}"
                })
                progress_bar.progress((i + 1) / len(headlines))

            progress_bar.empty()

            df = pd.DataFrame(results)

            # Dominant sentiment metric
            sentiment_counts = df["Sentiment"].value_counts()
            dominant_sentiment = sentiment_counts.idxmax()
            dominant_count = sentiment_counts.max()

            st.metric(
                label="Dominant Sentiment",
                value=dominant_sentiment,
                delta=f"{dominant_count}/{len(results)} headlines"
            )

            st.subheader("Results")

            # Style the dataframe with sentiment colors
            def style_sentiment(val):
                color_map = {
                    "Positive": COLORS["positive"],
                    "Negative": COLORS["negative"],
                    "Neutral": COLORS["neutral"]
                }
                color = color_map.get(val, "inherit")
                return f"color: {color}; font-weight: bold;"

            styled_df = df.style.map(style_sentiment, subset=["Sentiment"])
            st.dataframe(styled_df, use_container_width=True, hide_index=True)

            # CSV export
            csv = df.to_csv(index=False)
            st.download_button(
                "Download CSV",
                csv,
                "sentiment_results.csv",
                "text/csv",
                type="secondary"
            )
        else:
            st.warning("Please enter at least one headline to analyze.")

st.divider()

st.markdown("""
### About This Model

This application uses **ProsusAI/FinBERT**, a pre-trained NLP model specifically
fine-tuned for financial sentiment analysis. FinBERT is based on BERT (Bidirectional
Encoder Representations from Transformers) and has been trained on financial news
and communications to understand the nuances of financial language.

**Sentiment Categories:**
- **Positive**: Indicates favorable market conditions or news
- **Negative**: Indicates unfavorable market conditions or news
- **Neutral**: Indicates factual statements without strong sentiment
""")
