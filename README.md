# 🐦 Twitter Sentiment Analysis

A complete end-to-end NLP project for classifying tweets as **Positive** or **Negative** using machine learning.

---

## 📌 Project Overview

This project uses the **Sentiment140 dataset** (1.6 million tweets) to train a sentiment classification model. The final model is deployed as an interactive **Streamlit web app**.

---

## 🚀 Results

| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~79% |
| Linear SVM | ~81% |

---

## 🛠️ Tech Stack

- **Python**, Pandas, NumPy
- **NLTK** — text preprocessing, stopwords, lemmatization
- **Scikit-learn** — TF-IDF vectorization, Logistic Regression, Linear SVM
- **Streamlit** — web app deployment
- **Matplotlib**, Seaborn, WordCloud — data visualization

---

## 📁 Project Structure

```
twitter-sentiment-analysis/
│
├── twitter_sentiment_analysis.ipynb   # Main notebook (EDA + training)
├── app.py                             # Streamlit web app
├── sentiment_model.pkl                # Saved model
├── tfidf_vectorizer.pkl               # Saved TF-IDF vectorizer
├── requirements.txt                   # Dependencies
└── README.md
```

---

## ⚙️ How to Run

### 1. Clone the repo
```bash
git clone https://github.com/asadzaheer1/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download from [Kaggle Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) and place the CSV in the project folder.

### 4. Run the notebook
Open `twitter_sentiment_analysis.ipynb` in Jupyter or Google Colab and run all cells.

### 5. Launch the web app
```bash
streamlit run app.py
```

---

## 📊 Key Steps

1. **Data Loading** — Sentiment140 dataset, 1.6M tweets
2. **EDA** — sentiment distribution, word clouds
3. **Preprocessing** — lowercasing, URL/mention removal, stopword removal, lemmatization
4. **Feature Extraction** — TF-IDF with bigrams (50k features)
5. **Model Training** — Logistic Regression and Linear SVM
6. **Evaluation** — accuracy, classification report, confusion matrix
7. **Deployment** — Streamlit app

---

## 👤 Author

**Asad Zaheer**  
MSc Data Science — FAST-NUCES Islamabad  
[LinkedIn](https://www.linkedin.com/in/asad-zaheer-466356132) | [GitHub](https://github.com/asadzaheer1)
