# Email Spam Classifier

A TensorFlow LSTM that classifies emails as spam or ham, with an interactive command-line predictor.

## Results

Calculated from the confusion matrix on a balanced test set of 11,849 emails:

| Metric | Score |
|---|---|
| Accuracy | 98.18% |
| Precision (spam) | 97.50% |
| Recall (spam) | 98.89% |
| F1-score (spam) | 98.19% |

![Confusion matrix](output/confusion_matrix.png)

![Training curves](output/training_curves.png)

## Approach

- Remove duplicates and balance the classes by undersampling
- Remove links, symbols, and stop words
- Split into 70% training, 15% validation, and 15% test data
- Train a 64-unit LSTM on 64-dimensional embeddings with early stopping

## Getting Started

```bash
git clone https://github.com/Nandhu0107/email-spam-classifier-lstm.git
cd email-spam-classifier-lstm
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```bash
pip install -r requirements.txt
python spam_detection.py
python pred.py
```

Before running, place the dataset at `data/combined_data.csv`, with a `text` column and a `label` column (1 for spam, 0 for ham). The dataset (about 140 MB) and trained model are not included. `pred.py` also needs the dataset to draw word clouds.

## Limitations

The test data comes from the same source as the training data, so performance on current, real-world email may be lower.

## Author

**Nandhagopal Rajasekaran** | [GitHub](https://github.com/Nandhu0107) | [LinkedIn](https://www.linkedin.com/in/nandhagopal-r-/)
