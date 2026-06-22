import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# --- Page Config ---
st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="🐦",
    layout="centered"
)

# --- Load Model ---
@st.cache_resource
def load_model():
    with open('sentiment_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model()

# --- Text Cleaning ---
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_tweet(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

def predict(tweet):
    cleaned = clean_tweet(tweet)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    return prediction

# --- UI ---
st.title("🐦 Twitter Sentiment Analyzer")
st.markdown("**Built by Asad Zaheer** | NLP Project using Sentiment140 Dataset (1.6M Tweets)")
st.markdown("---")

st.markdown("### Enter a tweet or any text to analyze its sentiment:")

user_input = st.text_area("", placeholder="Type your tweet here...", height=120)

if st.button("Analyze Sentiment", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        result = predict(user_input)
        st.markdown("---")
        if result == 1:
            st.success("### 😊 Positive Sentiment")
            st.markdown("The tweet expresses a **positive** emotion or opinion.")
        else:
            st.error("### 😞 Negative Sentiment")
            st.markdown("The tweet expresses a **negative** emotion or opinion.")

st.markdown("---")
st.markdown("#### Try these examples:")
examples = [
    "I absolutely love this! Best thing ever 🎉",
    "This is terrible, I'm so disappointed.",
    "Can't wait for the weekend, feeling great!",
    "Worst experience I've ever had, never again."
]

for ex in examples:
    if st.button(ex, use_container_width=True):
        result = predict(ex)
        if result == 1:
            st.success(f"😊 Positive — \"{ex}\"")
        else:
            st.error(f"😞 Negative — \"{ex}\"")

st.markdown("---")
st.caption("Model: Linear SVM | Features: TF-IDF (50k, bigrams) | Dataset: Sentiment140 (1.6M tweets)")
