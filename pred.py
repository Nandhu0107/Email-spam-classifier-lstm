import json
from collections import Counter
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from wordcloud import WordCloud
import tensorflow as tf

nltk.download('stopwords')

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'combined_data.csv'
MODELS_DIR = BASE_DIR / 'models'
OUTPUTS_DIR = BASE_DIR / 'output'
OUTPUTS_DIR.mkdir(exist_ok=True)

MAX_VOCAB = 20000
MAX_LEN = 200
MAX_WORDS = 300

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = ' '.join(str(text).lower().split()[:1000])
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = [w for w in text.split()
             if w != 'escapenumber' and w not in stop_words and len(w) > 1]
    return ' '.join(words[:MAX_WORDS])

model = tf.keras.models.load_model(MODELS_DIR / 'spam_lstm.keras')

with open(MODELS_DIR / 'vocab.json') as f:
    vocab = json.load(f)

vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=MAX_VOCAB,
    output_mode='int',
    output_sequence_length=MAX_LEN,
    standardize=None,
    vocabulary=vocab)

def to_padded(texts):
    ids = vectorizer(np.array(texts.tolist())).numpy()
    seqs = [row[row != 0] for row in ids]
    return tf.keras.utils.pad_sequences(
        seqs, maxlen=MAX_LEN, padding='pre', truncating='post')

with open(MODELS_DIR / 'history.json') as f:
    hist = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(hist['accuracy'], label='train')
axes[0].plot(hist['val_accuracy'], label='validation')
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[1].plot(hist['loss'], label='train')
axes[1].plot(hist['val_loss'], label='validation')
axes[1].set_title('Loss')
axes[1].set_xlabel('Epoch')
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'training_curves.png')
plt.close()
print("Saved training_curves.png")

df = pd.read_csv(DATA_PATH)

for name, lab in [('spam', 1), ('ham', 0)]:
    sample = df[df['label'] == lab]['text'].sample(5000, random_state=42)
    sample = sample.apply(clean_text)
    freq = Counter(' '.join(sample).split())
    wc = WordCloud(width=800, height=400, background_color='white',
                   max_words=100).generate_from_frequencies(freq)
    wc.to_file(str(OUTPUTS_DIR / f'wordcloud_{name}.png'))
    print(f"Saved wordcloud_{name}.png")

def predict_email(text):
    cleaned = clean_text(text)
    if not cleaned.split():
        return None, None
    x = to_padded(pd.Series([cleaned]))
    prob = float(model.predict(x, verbose=0)[0][0])
    return ('SPAM' if prob >= 0.5 else 'HAM'), prob

examples = [
    "Make 5000 dollars per week working from home. No experience needed, no investment required. Thousands of people are already earning easy money with our proven system. Sign up now, spots are limited, and start earning cash this very week.",
    "Hi team, the meeting is moved to 3 pm tomorrow. Please bring the project report.",
]
print("Examples:")
for e in examples:
    label, prob = predict_email(e)
    print(f"{label} ({prob:.1%} spam) -> {e[:60]}...")

print("Type an email and press Enter. Type 'quit' to stop.")
while True:
    text = input("Email: ")
    if text.strip().lower() == 'quit':
        break
    label, prob = predict_email(text)
    if label is None:
        print("Not enough text to judge. Try a longer email.")
    else:
        print(f"Result: {label}  (spam probability: {prob:.1%})")