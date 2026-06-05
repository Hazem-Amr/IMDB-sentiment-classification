# IMDB Sentiment Analysis — Web App + API

This project provides a robust sentiment analysis system for movie reviews, trained on the IMDB dataset. It offers both a beautiful web frontend and a fully-featured REST API built with FastAPI.

## Features

* **Single Review Analysis**: Enter a review to get an immediate sentiment prediction (Positive/Negative) along with a confidence score.
* **Bulk Review Analysis**: Upload a CSV or text file containing multiple reviews. The app will process all reviews, provide aggregate statistics, and generate a final recommendation (e.g., "Highly Recommended", "Watch with Caution").
* **Smart Text Cleaning**: Includes robust preprocessing handling emojis, negations, stopwords, and lemmatization using NLTK.
* **REST API**: endpoints to seamlessly integrate the sentiment model into other applications.

## Model Testing & Technique Selection

During the development of this project, extensive testing was performed across various feature engineering and machine learning modeling techniques. This experimentation is documented in detail within the [`Task.ipynb`] notebook.

* **Feature Engineering Tested**: CountVectorizer vs. **TF-IDF Vectorizer**
* **Models Evaluated**: Logistic Regression, Naïve Bayes, Support Vector Machines (SVM), Random Forest, and Gradient Boosting.

After rigorous evaluation (measuring Accuracy, F1-Score, ROC-AUC, and analyzing Confusion Matrices), **TF-IDF (Term Frequency-Inverse Document Frequency) was found to be the most effective and robust technique** for extracting text features on this dataset, outperforming the alternatives and thereby being selected for the final deployed model.

## Project Structure

* `app.py`: The main FastAPI application containing API endpoints, text cleaning logic, and model loading.
* `saved_model/`: Directory containing the pre-trained Scikit-Learn model (`sentiment_model.pkl`) and TF-IDF vectorizer (`tfidf_vectorizer.pkl`).
* `static/`: Contains the static files (HTML, CSS, JS) for the web front-end.
* `Task.ipynb`: Jupyter Notebook detailing the data exploration, model training, and evaluation process.
* `requirements.txt`: Python dependencies.

## Installation

1. **Clone or Download** the repository.
2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

*Note: The app will automatically download the necessary NLTK data (stopwords, wordnet, omw-1.4) on its first run.*

## Usage

### Running the Web Server

Start the application using Uvicorn:

```bash
python -m uvicorn app:app --reload
```

Then, open your browser and navigate to:
* **Web UI**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
* **API Documentation**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) (Interactive Swagger UI)

### API Endpoints

* `POST /predict`: Submit a single review.
  * **Payload**: `{"review": "This movie was absolutely fantastic!"}`
  * **Response**: Sentiment, cleaned text, and confidence score.

* `POST /upload`: Upload a file of reviews.
  * **Payload**: Multipart form data with a `file` (CSV or text) and an optional `film_name`.
  * **Response**: Aggregate statistics, positive/negative percentages, and a final watch recommendation.

* `GET /health`: Check if the API and models are loaded successfully.

## Dependencies

* `fastapi`
* `uvicorn`
* `scikit-learn`
* `nltk`
* `pydantic`
* `python-multipart`
