# Email Spam Filtering with Multinomial Naive Bayes

How well does a word-count Naive Bayes model separate spam from legitimate email once copies of the same message cannot sit on both sides of the split? And where should the spam cut-off go if hiding a real email is ten times worse than letting a spam through? This was a course exercise in November 2023. In December 2026 it was re-evaluated with duplicate-aware splitting and a cost-based threshold.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/review-cost-dark.svg">
  <img alt="Line chart of cost per 1,000 emails against the spam threshold on a log-odds scale. Both the training out-of-fold curve and the held-out test curve are low near a log-odds of 0 (50%) and rise as the threshold moves to very high confidence, where more spam gets through. The threshold picked on training rows is +0.5." src="assets/review-cost-light.svg" width="720">
</picture>

## Result on 600 held-out messages (500 legitimate, 100 spam)

| Model | Legitimate sent to spam | Spam missed | Cost per 1,000 emails* |
|---|---|---|---|
| Always "not spam" | 0 of 500 | 100 of 100 | 166.7 |
| Naive Bayes, threshold picked on training rows (log-odds +0.5) | 0 of 500 | 8 of 100 | 13.3 |

\* Cost rule: 10 for each legitimate email sent to spam, 1 for each missed spam. The rule is an illustration, not a measured business cost.

How to read it: on this split the filter hid no legitimate mail and let 8 of 100 spam messages through. Naive Bayes scores are extreme: 99% of test scores are below 1% or above 99%. They are useful for ranking but should not be read as calibrated probabilities. The threshold is therefore set on the log-odds scale. On the training rows, a cut-off close to 50% gave the lowest cost; much stricter cut-offs let far more spam through for little gain. A different cost ratio, or newer email, could move the best cut-off.

Method ([`evaluate.py`](evaluate.py)):

- the notebook's text cleaning, word counts and `MultinomialNB`, fitted inside one pipeline on training text only;
- messages that are identical or near-identical (TF-IDF cosine of 0.9 or more) are grouped: 511 rows in 193 groups;
- a stratified group split puts every member of a group on the same side (2,399 train, 600 test).

Before grouping, the notebook's random split had 100 test messages with a near-copy in training, 39 of them exact copies. After grouping, 5 remain.

## One wrong prediction, explained with a fictional message

No real email from the dataset is shown here. This message was written for the explanation:

> reminder your dentist appointment is confirmed for tuesday at 3pm reply to reschedule

The model scores it 0.89 spam, so at the chosen threshold it would go to the spam folder. The words pulling it towards spam are *reply*, *your* and *appointment*, each far more common in the training spam than in the training ham (mailing-list discussion). *Tuesday* pulls the other way, and *3pm* was never seen in training, so it is ignored. The training ham is largely technical mailing-list traffic, so everyday personal mail looks unfamiliar to the model. A fictional but legitimate-sounding "your free trial ends today, click here" course notice is also scored as spam with near-certainty.

## Historical results (November 2023)

The original notebook reported 505 of 505 legitimate and 89 of 95 spam messages classified correctly on a random 80/20 split (99% accuracy). That matrix **replays exactly** today. Part of that split's test set had copies in training, as described above. The earlier README mentioned TF-IDF, engineered features and tuning. The notebook used plain word counts with default settings. Details: [docs/historical-results.md](docs/historical-results.md).

Original files, unchanged: [`Spam or not spam.ipynb`](Spam%20or%20not%20spam.ipynb) and the 2023 write-up [`Naive Bayes.pdf`](Naive%20Bayes.pdf).

## Data

[`spam_or_not_spam.csv`](spam_or_not_spam.csv): 3,000 rows with `email` (lower-cased text with numbers replaced by `NUMBER` and links by `URL`) and `label` (1 = spam, 0 = not spam): 2,500 legitimate and 500 spam, one empty. The notebook does not cite a source. The style matches public versions of the SpamAssassin public corpus, a set of early-2000s mailing-list and spam messages, so treat that attribution as probable rather than confirmed. The messages are real and contain names of mailing-list participants. For that reason this repository's code and README never display them.

Limitations: one old corpus, a single split, an illustrative cost ratio, and ham dominated by technical mailing lists.

## Reproduce

```bash
python -m pip install -r requirements.txt
python evaluate.py              # writes results/metrics.json (a few seconds)
python -m pytest -q             # 6 checks, including the historical replay
python scripts/make_chart.py    # redraws assets/
```

Tested with Python 3.14.6, scikit-learn 1.9.0, scipy 1.18.0 and pandas 3.0.3.

Coursework by Hafiz Zain Waheed, re-evaluated in 2026. More work: [zainwaheed.com](https://zainwaheed.com/).
