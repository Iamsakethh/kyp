import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from deep_translator import GoogleTranslator

# --------------------------------------------------------
# 1️⃣ LOAD MODELS
# --------------------------------------------------------
@st.cache_resource
def load_sentiment_model():
    model_path = "bert_finetuned_3class_final"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True)

@st.cache_resource
def load_fake_model():
    model = joblib.load("model/new_fake_model.joblib")
    feature_cols = joblib.load("model/new_fake_model_features.joblib")
    return model, feature_cols

bert_pipe = load_sentiment_model()
fake_model, fake_feature_cols = load_fake_model()
analyzer = SentimentIntensityAnalyzer()

# --------------------------------------------------------
# 2️⃣ HELPER FUNCTIONS
# --------------------------------------------------------
def translate_to_english(text):
    try:
        return GoogleTranslator(source="auto", target="en").translate(str(text))
    except:
        return text

def clean_text(t):
    return str(t).strip().replace("\n", " ").replace("  ", " ")

# --------------------------------------------------------
# ADVANCED FEATURE EXTRACTION (same as training)
# --------------------------------------------------------
def extract_features_for_prediction(text):
    translated = translate_to_english(text)
    clean = clean_text(translated)

    df = pd.DataFrame({"review": [clean]})

    df["text_len"] = df["review"].apply(len)
    df["word_count"] = df["review"].apply(lambda x: len(x.split()))
    df["avg_word_len"] = df["review"].apply(
        lambda x: np.mean([len(w) for w in x.split()]) if len(x.split()) > 0 else 0
    )
    df["exclaim_count"] = df["review"].apply(lambda x: x.count("!"))
    df["punct_ratio"] = df["review"].apply(
        lambda x: sum(1 for c in x if c in ".,?!") / max(1, len(x))
    )
    df["caps_ratio"] = df["review"].apply(
        lambda x: sum(1 for w in x.split() if w.isupper()) / max(1, len(x.split()))
    )
    df["sentiment"] = df["review"].apply(
        lambda x: analyzer.polarity_scores(x)["compound"]
    )
    df["lexical_richness"] = df["review"].apply(
        lambda x: len(set(x.split())) / max(1, len(x.split()))
    )
    df["repetition_ratio"] = df["review"].apply(
        lambda x: sum(x.lower().count(w.lower()) > 1 for w in set(x.split())) / max(1, len(x.split()))
    )
    df["stopword_ratio"] = df["review"].apply(
        lambda x: sum(1 for w in x.split() if w.lower() in ["the","is","and","to","are","was"]) / max(1, len(x.split()))
    )
    df["exaggeration"] = df["review"].apply(
        lambda x: len(re.findall(r"(amazing|awesome|best|must buy|incredible|fantastic)", x.lower()))
    )
    df["adjective_ratio"] = df["review"].apply(
        lambda x: sum(1 for w in x.split() if w.lower().endswith("y") or w.lower().endswith("ive")) / max(1, len(x.split()))
    )
    df["adverb_ratio"] = df["review"].apply(
        lambda x: sum(1 for w in x.split() if w.lower().endswith("ly")) / max(1, len(x.split()))
    )
    df["emoji_count"] = df["review"].apply(
        lambda x: sum(1 for c in x if c in "😀😁😂🤣😍❤️🔥👍👌🙏🥳😭😡⭐✨")
    )

    # Ensure same feature order as training
    return df[fake_feature_cols]


# --------------------------------------------------------
# FAKE REVIEW PREDICTOR
# --------------------------------------------------------
def predict_fake(text):
    X = extract_features_for_prediction(text)
    prob = fake_model.predict_proba(X)[0][1]

    THRESHOLD = 0.80  # good for balanced accuracy
    label = "Suspicious" if prob > THRESHOLD else "Genuine"

    return label, float(prob)


# --------------------------------------------------------
# BERT SENTIMENT ANALYSIS
# --------------------------------------------------------
def get_bert_sentiment(text):
    result = bert_pipe(text)[0]
    labels = ["Negative", "Neutral", "Positive"]
    scores = [r["score"] for r in result]
    label = labels[np.argmax(scores)]
    score = float(np.max(scores))
    return label, score


# --------------------------------------------------------
# 3️⃣ STREAMLIT UI
# --------------------------------------------------------
st.set_page_config(page_title="Multilingual Fake Review Detector", layout="wide")
st.title("🌍 Know Your Product - A Multilingual Sentiment & Fake Review Analyzer.")

mode = st.radio("Choose mode:", ["📝 Single Review", "📂 Upload CSV"])


# --------------------------------------------------------
# 📝 SINGLE REVIEW MODE
# --------------------------------------------------------
if mode == "📝 Single Review":
    user_input = st.text_area("Enter a comment (ANY LANGUAGE):", height=150)

    if st.button("Analyze"):
        if not user_input.strip():
            st.warning("Please enter a review.")
        else:
            with st.spinner("Analyzing..."):
                translated = translate_to_english(user_input)
                translated_clean = clean_text(translated)

                sentiment_label, sentiment_score = get_bert_sentiment(translated_clean)
                fake_label, fake_prob = predict_fake(user_input)

            st.subheader("🌐 Translated to English")
            st.info(translated_clean)

            st.subheader("🧠 Sentiment Analysis")
            st.write(f"**Sentiment:** {sentiment_label}")
            st.write(f"**Score:** {sentiment_score:.2f}")

            st.subheader("🚨 Fake Review Detection")
            st.write(f"**Prediction:** {fake_label}")
            st.write(f"**Fake Probability:** {fake_prob:.2f}")

            if sentiment_label == "Positive":
                st.success("😊 Positive Review")
            elif sentiment_label == "Negative":
                st.error("😞 Negative Review")
            else:
                st.info("😐 Neutral Review")


# --------------------------------------------------------
# 📂 CSV MODE
# --------------------------------------------------------
elif mode == "📂 Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV (must contain 'review' column):", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        if "review" not in df.columns:
            st.error("CSV must include a column named 'review'")
        else:
            st.success(f"Loaded {len(df)} reviews")

            if st.button("Analyze CSV"):
                with st.spinner("Processing reviews..."):
                    results = []

                    for r in df["review"]:
                        translated = translate_to_english(r)
                        clean = clean_text(translated)
                        sentiment_label, sentiment_score = get_bert_sentiment(clean)
                        fake_label, fake_prob = predict_fake(r)

                        results.append([
                            r, clean, sentiment_label,
                            sentiment_score, fake_label, fake_prob
                        ])

                    result_df = pd.DataFrame(
                        results,
                        columns=["Original Review", "Translated Review",
                                 "Sentiment", "Sentiment Score",
                                 "Fake Label", "Fake Probability"]
                    )

                st.subheader("📊 Analysis Results")
                st.dataframe(result_df, use_container_width=True)

                st.subheader("📈 Dashboard")
                col1, col2 = st.columns(2)

                with col1:
                    st.write("### Sentiment Distribution")
                    fig, ax = plt.subplots()
                    result_df["Sentiment"].value_counts().plot.pie(autopct="%1.1f%%", ax=ax)
                    st.pyplot(fig)

                with col2:
                    st.write("### Fake vs Genuine")
                    fig2, ax2 = plt.subplots()
                    result_df["Fake Label"].value_counts().plot.bar(ax=ax2)
                    st.pyplot(fig2)

                csv_download = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Results CSV",
                    csv_download,
                    "analyzed_reviews.csv",
                    "text/csv"
                )
