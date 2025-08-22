# Sentiment Analysis using Linear SVM

Classify Amazon product reviews as Positive or Negative using a simple, fast, and effective text-classification pipeline built with TF‑IDF features and a Linear SVM.

## What's inside
- Text preprocessing (lowercasing, URL removal, non‑alpha filtering, tokenization, stopword removal, stemming)
- TF‑IDF feature extraction (unigrams + bigrams, up to 10k features)
- LinearSVC model (C=0.5, max_iter=2000)
- Clear evaluation (accuracy, classification report, row‑normalized confusion matrix, ROC/AUC)
- Saved artifacts: `tfidf_vectorizer.pkl`, `linear_svc_model.pkl`

Dataset: Amazon Reviews Polarity (Kaggle)
https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews/data

---

## Quick start (Windows PowerShell)
1. Install dependencies
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install --upgrade pip; pip install numpy pandas matplotlib seaborn nltk scikit-learn joblib
```

2. Download NLTK data (first run only; also handled in the notebook)
```powershell
python - << 'PY'
import nltk
nltk.download('stopwords')
nltk.download('punkt')
PY
```

3. Place `train.csv` and `test.csv` in the project root (same folder as the notebook).

4. Open and run `Sentiment_Analysis.ipynb` (VS Code or Jupyter). The notebook samples the training data to speed up execution.

---

## How we get ~85% accuracy
This project aims for a practical baseline around 85% accuracy on held‑out test data while keeping training fast:

- Sampling: Train on a random sample of ~20,000 reviews from `train.csv` (`random_state=42` for reproducibility).
- Preprocessing: Lowercasing, URL removal, non‑alphabetic filtering, tokenization, English stopword removal, and stemming (Snowball).
- Features: TF‑IDF with up to 10,000 features and n‑grams (1,2) to capture common phrases.
- Model: LinearSVC with C=0.5 and max_iter=2000 offers a strong linear baseline for sparse text.
- Evaluation: Accuracy and full classification report, a row‑normalized confusion matrix (percent by true label), and ROC/AUC (class 2 treated as positive).

Because results depend on sample size, random seed, and compute environment, your exact numbers may vary a bit around ~85%.

---

## Reproduce the results
Open `Sentiment_Analysis.ipynb` and run cells in order. Key details:

- Training subset size can be adjusted via `sample_size` (defaults to 20,000 in the notebook).
- Test set is read with `nrows=100000` to align with training scale and keep evaluation quick.
- The confusion matrix in the notebook is standardized (row‑normalized) and displayed as percentages.
- Saved artifacts (`tfidf_vectorizer.pkl`, `linear_svc_model.pkl`) are written to the project root.

At the end, you should see:
- Accuracy near 85% (± a few points)
- Classification report with balanced precision/recall
- Confusion matrix heatmap (percentages per actual class)
- ROC curve with area under the curve reported

---

## Using the saved model
The notebook defines a `predict_sentiment(text)` helper that preprocesses input, vectorizes with the saved TF‑IDF, and predicts with the trained SVM.

Example (in the notebook):

```python
print(predict_sentiment("The product quality exceeded my expectations. Great value for the price!"))
```

Artifacts saved:
- `tfidf_vectorizer.pkl` — TF‑IDF vectorizer
- `linear_svc_model.pkl` — Trained LinearSVC classifier

You can load them later with `joblib.load(...)` to serve predictions in another script or service.

---

## Notes and tips
- To trade accuracy for speed, reduce `sample_size`; to improve accuracy, increase it if resources allow.
- Keep `random_state` fixed to make experiments reproducible.
- Consider cleaning emojis/hashtags or using lemmatization as alternatives to stemming for different domains.

---

## Next steps
- Hyperparameter tuning (e.g., C, max_features, n‑gram range)
- Class‑weighting for any imbalance
- Try calibrated probabilities or Platt scaling for better thresholding
- Explore deep learning models (e.g., BERT (future project)) for further gains