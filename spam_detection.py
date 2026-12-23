from pathlib import Path
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
import re
import json
from wordcloud import WordCloud
import tensorflow as tf

nltk.download('stopwords')
base_dir = Path(__file__).resolve().parent
data_path = base_dir / 'data' / 'combined_data.csv'
models_path = base_dir / 'models'
output_path = base_dir / 'output'
models_path.mkdir(exist_ok=True)
output_path.mkdir(exist_ok=True)

df=pd.read_csv(data_path)
print(df.head())
print(df['label'].value_counts())
print(df.info())
print(df.isnull().sum())

df=df.drop_duplicates(subset=['text'])
spam=df[df['label']==1]
ham=df[df['label']==0]
n=min(len(spam),len(ham))
spam=spam.sample(n,random_state=42)
ham=ham.sample(n,random_state=42)

df=pd.concat([spam,ham]).sample(frac=1,random_state=42).reset_index(drop=True)
print(df['label'].value_counts())
stop_words=set(stopwords.words('english'))
max_words=300

def clean_text(text):
    text = ' '.join(str(text).lower().split()[:1000])  
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text) 
    text = re.sub(r'[^a-z\s]', ' ', text)               
    words = [w for w in text.split() if w != 'escapenumber' and w not in stop_words and len(w) > 1]
    return ' '.join(words[:max_words])
df['text']=df['text'].apply(clean_text)
df=df[df['text'].str.strip().str.len() >= 3].reset_index(drop=True)

print(df['label'].value_counts())
print(df.head(5))

x_train, x_temp, y_train, y_temp = train_test_split(df['text'], df['label'], test_size=0.30, random_state=42, stratify=df['label'])
x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

max_vocab_size = 20000
max_len = 200
lengths = x_train.str.split().apply(len)
print(lengths.describe(percentiles=[0.5, 0.75, 0.9]))
vectorizer = tf.keras.layers.TextVectorization(max_tokens=max_vocab_size,output_mode='int',output_sequence_length=max_len,standardize=None)
vectorizer.adapt(np.array(x_train.tolist()))

def to_padded(texts):
    ids = vectorizer(np.array(texts.tolist())).numpy()
    seqs = [row[row != 0] for row in ids]         
    return tf.keras.utils.pad_sequences(seqs, maxlen=max_len, padding='pre', truncating='post')
x_train_pad = to_padded(x_train)
x_val_pad = to_padded(x_val)
x_test_pad = to_padded(x_test)


y_train = y_train.to_numpy()
y_val = y_val.to_numpy()
y_test = y_test.to_numpy()
vocab = vectorizer.get_vocabulary()
print(len(vocab[:10]))
print(x_train_pad.shape)
print(x_train.iloc[0][:150])
print(x_train_pad[0][:25])

model = tf.keras.Sequential([tf.keras.layers.Input(shape=(max_len,))])
model.add(tf.keras.layers.Embedding(input_dim=max_vocab_size, output_dim=64))
model.add(tf.keras.layers.LSTM(64))
model.add(tf.keras.layers.Dense(32, activation='relu'))
model.add(tf.keras.layers.Dropout(0.5))
model.add(tf.keras.layers.Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy',tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')])
model.summary()

early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
history = model.fit(x_train_pad, y_train, validation_data=(x_val_pad, y_val), epochs=10, batch_size=64, callbacks=[early_stopping])

model.save(models_path / 'spam_lstm.keras')
with open(models_path / 'history.json', 'w') as f:
    json.dump(history.history, f)
with open(models_path / 'vocab.json', 'w') as f:
    json.dump(vectorizer.get_vocabulary(), f)
print("Model, history and vocabulary saved to the models folder")

y_prob = model.predict(x_test_pad).ravel()
y_pred = (y_prob > 0.5).astype(int)
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam'], digits=4))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=['Ham', 'Spam']).plot(cmap=plt.cm.Blues)
plt.savefig(output_path / 'confusion_matrix.png')
plt.close()