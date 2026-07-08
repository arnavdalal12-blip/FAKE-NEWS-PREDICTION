import streamlit as st
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import re
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle
import joblib

dataset=pd.read_csv('True.csv')


# Load models and encoders
with open('labelencoder.pkl', 'rb') as f:
    le = pickle.load(f)

with open('CountVectorizer.pkl', 'rb') as f:
    cv = pickle.load(f)

with open('classifier.joblib', 'rb') as f:
    classifier = joblib.load(f)

with open('subject.pkl', 'rb') as f:
    subjects = pickle.load(f)

# NLTK setup
nltk.download('stopwords')

# Streamlit UI
st.title("📰 Fake News Prediction App")
st.write("Enter the details of a news article to check whether it's real or fake.")

title = st.text_input("📝 Title of the News Article")
input_text = st.text_area("📄 Full News Article", height=200)

st.write("📅 Date of Publication")
date = st.date_input("Select Date")
date = pd.to_datetime(date)
day = date.day
month = date.month
year = date.year
day_of_week = date.dayofweek
timestamp = int(date.timestamp())

# Subject dropdown
subject = st.selectbox("🧠 Subject", options=subjects, index=0)

# Encode subject using already fitted label encoder
encoded_subject = le.transform([subject])[0] if subject else 0

# Prepare numeric features
X_numeric = np.array([[day, month, year, day_of_week, timestamp, encoded_subject]])

# Prediction button
if st.button("🔍 Predict"):
    if title and input_text:
        # Preprocess text
        news = title + " " + input_text
        news = re.sub('[^a-zA-Z]', ' ', news)
        news = news.lower().split()

        ps = PorterStemmer()
        all_stopwords = stopwords.words('english')
        if 'not' in all_stopwords:
            all_stopwords.remove('not')

        news = [ps.stem(word) for word in news if word not in set(all_stopwords)]
        news = ' '.join(news)

        # Vectorize and predict
        X_text = cv.transform([news]).toarray()
        X_final = np.hstack((X_text, X_numeric))
        prediction = classifier.predict(X_final)
        result = "🟥 Fake News" if prediction[0] == 1 else "🟩 Real News"

        st.success(f"The article is predicted to be: **{result}**")
    else:
        st.warning("⚠️ Please enter both the title and the news article.")
