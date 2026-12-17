# Historical results (original notebook, November 2023)

Source: stored output of [`Spam or not spam.ipynb`](../Spam%20or%20not%20spam.ipynb), kept unchanged.
[`Naive Bayes.pdf`](../Naive%20Bayes.pdf) is the 2023 write-up, kept as a historical artifact (not re-checked in this review).

Cell 9 reported, on a random 80/20 split (`random_state=42`, 600 test messages):

| | Predicted ham | Predicted spam |
|---|---|---|
| Ham (505) | 505 | 0 |
| Spam (95) | 6 | 89 |

Accuracy 99%, spam recall 0.94, spam precision 1.00.

Status in December 2026: this matrix **replays exactly** with `python evaluate.py`
(`historical_replay` in `results/metrics.json`, checked by `tests/test_evaluate.py`).

Review notes:

- The vectorizer was fitted on training text only, which is correct.
- The random split left 39 test messages with an exact copy in the training rows, and 100 with a near-copy (TF-IDF cosine of 0.9 or more). `evaluate.py` groups near-copies before splitting; after that, 5 test messages still have a near-copy in training.
- The earlier README described TF-IDF features, extra engineered features and parameter tuning. The notebook uses plain word counts with default settings; the new README describes what the code does.
