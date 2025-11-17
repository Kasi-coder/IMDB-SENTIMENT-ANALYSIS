import streamlit as st
import joblib
import re
import nltk
import pandas as pd
import os
from nltk.corpus import stopwords

# Download NLTK stopwords (first time only)
nltk.download('stopwords')

# Load model and vectorizer
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Set of stopwords
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

# Function to save review to CSV
def save_review(review, sentiment):
    file_path = "user_reviews.csv"
    
    new_data = pd.DataFrame({
        "review": [review],
        "sentiment": ["Positive" if sentiment == 1 else "Negative"]
    })
    
    # If file already exists → append data
    if os.path.exists(file_path):
        existing_data = pd.read_csv(file_path)
        updated_data = pd.concat([existing_data, new_data], ignore_index=True)
        updated_data.to_csv(file_path, index=False)
    else:
        # Create new file
        new_data.to_csv(file_path, index=False)

# Streamlit UI setup
st.set_page_config(page_title="IMDB Sentiment Analyzer", page_icon="🎬")
st.title("🎬 IMDB Movie Review Sentiment Analyzer")
st.markdown("Enter a movie review below and see if it’s **Positive** or **Negative**!")

# User input
review = st.text_area("Enter your review here:")

# Predict sentiment
if st.button("Analyze Sentiment"):
    if review.strip() == "":
        st.warning("⚠️ Please enter a review before clicking Analyze.")
    else:
        cleaned = clean_text(review)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        
        # Show prediction
        if prediction == 1:
            st.success("🎉 This is a **Positive** review!")
        else:
            st.error("😞 This is a **Negative** review.")
        
        # Save to CSV
        save_review(review, prediction)
        st.info("📁 Review saved to *user_reviews.csv*")
