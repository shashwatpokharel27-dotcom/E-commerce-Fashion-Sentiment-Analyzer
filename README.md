# **ReviewRadar AI: E-Commerce Sentiment Analyzer API**

An end-to-end NLP (Natural Language Processing) classification pipeline deployed as a high-performance FastAPI microservice. This system processes raw e-commerce reviews, integrates categorical metadata variations, handles data imbalance, and outputs clear, structured sentiment predictions along with precision confidence scores and actionable customer support flags.

---

## **🚀 Key Features**

* **Complete NLP Preprocessing Pipeline:** Features custom tokenization, lowercasing, regex-driven symbol stripping, NLTK stopword elimination, and grammatical Porter Stemming.
* **Robust Feature Engineering:** Combines high-dimensional TF-IDF text vectors with one-hot encoded product traits (Size and Color dummy columns) and historical numeric metrics.
* **Production-Ready API Response:** Built using FastAPI and Pydantic schemas, returning structured, nested JSON objects complete with class probabilities.
* **Automated Business Logic:** Automatically evaluates model confidence intervals (`predict_proba`) to instantly raise priority support flags for frustrated customers.

---

## 📂 Repository Structure
```text
project2/
│
├── Model/                      # Compressed ML Artifacts (Excluded from Git)
│   ├── dummy_cols.pkl          # One-Hot Encoding Template
│   ├── sentiment_model.pkl     # Trained Classifier Binary
│   └── tfidf.pkl               # Fitted TF-IDF Vectorizer Matrix
│
├── Model_training/             
│   └── main.ipynb              # Jupyter Notebook containing EDA & Pipeline Training
│
├── main.py                     # Primary FastAPI Application Gateway
├── requirements.txt            # Isolated Production Dependency Mapping
└── .gitignore                  # Active Git Tracking Exclusions

```

---

## 📦 Local Installation & Setup

### 1. Environment Activation

Ensure you are inside the `project2` workspace directory within your terminal, then activate your Python virtual environment:

```bash
# Windows PowerShell
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& "..\..\venv\Scripts\Activate.ps1")

```

### 2. Dependency Resolution

Install the exact versions of the core machine learning and API routing engines required by the service:

```bash
pip install -r requirements.txt

```

### 3. Initialize the Core Application Server

Launch the local Uvicorn ASGI production server instance with hot-reloading active:

```bash
python -m uvicorn main:app --reload

```

---

## 🔬 API Verification & Interactive Documentation

Once the server terminal reads `Application startup complete`, open your web browser and navigate to:
👉 **`http://127.0.0.1:8000/docs`**

FastAPI will serve an interactive, self-documenting Swagger UI suite. You can use the built-in interface to pass custom JSON testing bodies directly to the `/predict` endpoint.

### Example Input Request Payload

```json
{
  "review": "The material is terrible and it tore after a single wash.",
  "summary": "Horrible quality piece",
  "size": "small",
  "color": "black",
  "verified": 1,
  "year": 2026
}

```

### Example Output Response Payload

```json
{
  "status": "success",
  "analysis": {
    "sentiment": "Negative",
    "prediction_code": 0,
    "confidence": "94.50%"
  },
  "actionable_insights": {
    "flag_for_customer_support": true,
    "alert_priority": "High"
  },
  "metadata": {
    "processed_text": "horribl qualiti piec materi terribl tore singl wash",
    "char_count": 55,
    "raw_probabilities": {
      "negative": 0.945,
      "positive": 0.055
    }
  }
}

```

## 🛠️ Built With

* **FastAPI & Pydantic:** High-performance web layer validation and documentation mapping.
* **Scikit-Learn & Joblib:** Core Machine Learning infrastructure, pipeline structuring, and serialization.
* **NLTK (Natural Language Toolkit):** Foundational linguistic algorithms and morphological token filtering.
* **Pandas & SciPy:** Sparse array operations, multidimensional row combining, and DataFrame manipulations.

```

---

### 🚀 Final Push Command
Once you save this file into your `project2` folder, sync your repository to the cloud by running this last sequence in your terminal:

```powershell
git add README.md
git commit -m "Docs: Added comprehensive production-ready README"
git push origin main

```
