# ==============================================================
# Fake Job Posting Detection System - Streamlit Deployment
# Final Model: Logistic Regression with threshold = 0.4
# ==============================================================

# --------------------------------------------------------------
# Import Required Libraries
# --------------------------------------------------------------
import streamlit as st       # Framework for building interactive web apps
import pickle                # Used for loading serialized ML objects
import re                    # Regular expression module for text preprocessing
import nltk                  # NLP toolkit for linguistic processing
from nltk.corpus import stopwords  # Stopword corpus from NLTK

# --------------------------------------------------------------
# Load Trained Model and Vectorizer
# --------------------------------------------------------------
# Load pre-trained Logistic Regression model from disk.
# The model was trained on TF-IDF features extracted from job descriptions.
# "rb" mode ensures binary reading of serialized object.
model = pickle.load(open("model.pkl", "rb"))

# Load the TF-IDF vectorizer used during training.
# IMPORTANT: The same vectorizer must be used during inference
# to ensure feature consistency between training and deployment.
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# --------------------------------------------------------------
# Stopword Initialization
# --------------------------------------------------------------
# Download stopwords corpus (only required first time in environment)
# Stopwords are common words that do not contribute meaningful information
# for classification (e.g., 'the', 'is', 'and').
nltk.download('stopwords')

# Convert stopword list into a set for O(1) lookup time
stop_words = set(stopwords.words('english'))

# --------------------------------------------------------------
# Text Preprocessing Function
# --------------------------------------------------------------
def clean_text(text):
    """
    Preprocess input text to match training-time transformations.
    Steps:
    1. Lowercasing (normalize case variations)
    2. Remove non-alphabetic characters
    3. Tokenization (split into words)
    4. Stopword removal
    5. Rejoin tokens into cleaned string
    This ensures consistency between training and inference pipelines.
    """
    # Normalize case to reduce vocabulary size
    text = text.lower()

    # Remove numbers, punctuation, and special symbols
    # Keeps only alphabetic characters
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    # Tokenize text into individual words
    words = text.split()

    # Remove stopwords to improve signal-to-noise ratio
    words = [w for w in words if w not in stop_words]

    # Return cleaned text as a single string
    return " ".join(words)

# --------------------------------------------------------------
# Streamlit User Interface Setup
# --------------------------------------------------------------
st.title("Fake Job Posting Detection System")
st.write("Enter a job description below to check if it is Real or Fake.")

# Text area widget for multi-line job description input
user_input = st.text_area("Job Description")

# --------------------------------------------------------------
# Prediction Workflow (Triggered on Button Click)
# --------------------------------------------------------------
if st.button("Predict"):

    # Validate empty input to prevent model errors
    if user_input.strip() == "":
        st.warning("Please enter a job description.")

    else:
        # Step 1: Preprocess user input using defined NLP pipeline
        cleaned = clean_text(user_input)

        # Step 2: Convert cleaned text into TF-IDF feature vector
        # TF-IDF transforms textual data into numerical representation
        # compatible with machine learning models.
        transformed = vectorizer.transform([cleaned])

        # Step 3: Obtain probability estimates for each class
        # predict_proba returns:
        # [Probability_of_Class_0 (Real), Probability_of_Class_1 (Fraud)]
        proba = model.predict_proba(transformed)[0][1]

        # Step 4: Apply custom decision threshold of 0.4
        # Default threshold in binary classification is 0.5.
        # Lowered to 0.4 to increase fraud sensitivity (improve recall).
        # This aligns with threshold tuning applied during model evaluation,
        # which improved recall to 0.87 for the fraudulent class.
        if proba > 0.4:
            prediction = 1  # Classified as Fraudulent
        else:
            prediction = 0  # Classified as Real

        # Step 5: Display prediction result using color-coded UI feedback
        if prediction == 1:
            st.error("⚠️ This job posting is likely FAKE.")
            # Display fraud probability score with 2 decimal precision
            st.write(f"Fraud Probability: {proba:.2f}")
        else:
            st.success("✅ This job posting appears REAL.")
            # Display fraud probability score with 2 decimal precision
            st.write(f"Fraud Probability: {proba:.2f}")