import re
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field 
from scipy.sparse import hstack
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Initialize NLTK Assets Safely
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
ps = PorterStemmer()

def clean_text(text):        
    text = text.split()                                
    text = [ps.stem(word) for word in text if word not in stop_words]
    return " ".join(text)

# Initialize FastAPI
app = FastAPI(title="E-commerce Fashion Sentiment Analyzer API", version="1.0")

# Loading Trained Artifacts
try:
    model = joblib.load("Model/sentiment_model.pkl")
    tfidf = joblib.load("Model/tfidf.pkl")
    dummy_cols = joblib.load("Model/dummy_cols.pkl")
    print("All ML models and templates loaded successfully!")
except Exception as e:
    print(f"Error loading files: {e}.")

# Defining the Expected API Input Schema with User Information
class InferenceRequest(BaseModel):
    review: str = Field(
        description="The main text body of the customer review.",
        examples=["This product was amazing and great quality!"]
    )
    summary: str = Field(
        default="",
        description="Optional brief headline or title of the review. Leave empty if not provided.",
        examples=["Good quality product"]
    )
    size: str = Field(
        description="The size variant of the item purchased. Input will automatically be standardized to lowercase.",
        examples=["small", "large"]
    )
    color: str = Field(
        description="The color variant of the item purchased. Input will automatically be standardized to lowercase.",
        examples=["whitish red", "black"]
    )
    verified: int = Field(
        description="Purchase verification status. Use 1 for a verified purchase, 0 for unverified.",
        examples=[1, 0]
    )
    year: int = Field(
        description="The year the review was posted.",
        examples=[2024, 2026]
    )

# Prediction Endpoint
@app.post("/predict")
def predict_sentiment(data: InferenceRequest):
    try:
        # Calculate Length Features dynamically
        review_length = len(str(data.review))
        summary_length = len(str(data.summary))

        # Clean and Preprocess Combined Text (Summary + Review)
        full_review_text = f"{data.summary} {data.review}"
        clean_review_text = re.sub(r'[^a-zA-Z]', ' ', full_review_text).lower()
        clean_review_text = clean_text(clean_review_text)
        
        # Vectorize Text Feature
        vector_t = tfidf.transform([clean_review_text])

        # Process Dummy Variables Safely
        new_dummies = pd.DataFrame(0, index=[0], columns=dummy_cols)
        size_col = f'size_{data.size.strip().lower()}'
        color_col = f'color_{data.color.strip().lower()}'

        if size_col in new_dummies.columns:
            new_dummies.at[0, size_col] = 1
        if color_col in new_dummies.columns:
            new_dummies.at[0, color_col] = 1

        # Structure Numeric Columns 
        numeric_vals = pd.DataFrame([[data.verified, review_length, summary_length, data.year]])

        # Combine Features in Exact Training Order (Text -> Dummies -> Numerics)
        X_final = hstack([vector_t, new_dummies, numeric_vals])

        # Execute Model Prediction
        prediction = model.predict(X_final)[0]
        sentiment_label = "Positive" if prediction == 1 else "Negative"

        return {
            "prediction": int(prediction),
            "sentiment": sentiment_label,
            "processed_review": clean_review_text,
            "metrics": {
                "review_length": review_length,
                "summary_length": summary_length
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Error: {str(e)}")

# Root health-check endpoint
@app.get("/")
def health_check():
    return {"status": "API is live and ready for inference"}