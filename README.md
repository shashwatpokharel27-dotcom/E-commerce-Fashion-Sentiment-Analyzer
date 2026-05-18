# **ReviewRadar AI: E-Commerce Sentiment Analyzer API**

An end-to-end NLP (Natural Language Processing) classification pipeline deployed as a high-performance FastAPI microservice. This system processes raw e-commerce reviews, integrates categorical metadata variations, handles data imbalance, and outputs clear, structured sentiment predictions along with precision confidence scores and actionable customer support flags.

---

## **🚀 Key Features**

* **Complete NLP Preprocessing Pipeline:** Features custom tokenization, lowercasing, regex-driven symbol stripping, NLTK stopword elimination, and grammatical Porter Stemming.
* **Robust Feature Engineering:** Combines high-dimensional TF-IDF text vectors with one-hot encoded product traits (Size and Color dummy columns) and historical numeric metrics.
* **Production-Ready API Response:** Built using FastAPI and Pydantic schemas, returning structured, nested JSON objects complete with class probabilities.
* **Automated Business Logic:** Automatically evaluates model confidence intervals (`predict_proba`) to instantly raise priority support flags for frustrated customers.

---

## **📁 Repository Structure**

* **project2/**
    * **Model/** — *Compressed ML Artifacts (Excluded from Git tracking)*
        * **dummy_cols.pkl** — *One-Hot Categorical Encoding Template Switch matrix*
        * **sentiment_model.pkl** — *Main Trained Classifier Machine Learning Binary*
        * **tfidf.pkl** — *Fitted Text Frequency-Inverse Document Vectorizer Matrix*
    * **Model_training/** — *Core Pipeline Training Workspace*
        * **main.ipynb** — *Jupyter Notebook containing full EDA, data balance, & model tuning*
    * **main.py** — *Primary High-Performance FastAPI Application API Gateway*
    * **requirements.txt** — *Isolated Production Module Dependency Mapping*
    * **.gitignore** — *Active Folder Tracking Rules & File Exclusions*

---

## **📦 Local Installation & Setup**

### **1. Environment Activation**

Ensure you are inside the `project2` workspace directory within your terminal, then activate your Python virtual environment:

```bash
# Windows PowerShell
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& "..\..\venv\Scripts\Activate.ps1")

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
  "review": "This product was amazing and great quality!",
  "summary": "Good quality product",
  "size": "small",
  "color": "black",
  "verified": 1,
  "year": 2026
}
```

### Example Output Response Payload

```json
{
  "prediction": 1,
  "sentiment": "Positive",
  "processed_review": "good qualiti product product amaz great qualiti",
  "metrics": {
    "review_length": 43,
    "summary_length": 20
  }
}

```

## 🛠️ Built With

* **FastAPI & Pydantic:** High-performance web layer validation and documentation mapping.
* **Scikit-Learn & Joblib:** Core Machine Learning infrastructure, pipeline structuring, and serialization.
* **NLTK (Natural Language Toolkit):** Foundational linguistic algorithms and morphological token filtering.
* **Pandas & SciPy:** Sparse array operations, multidimensional row combining, and DataFrame manipulations.

```

