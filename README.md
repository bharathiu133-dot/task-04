# =========================================
# TASK 04 – Sentiment Analysis & Visualization
# =========================================

import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# ---------------------------------
# 1. Load Dataset
# ---------------------------------
df = pd.read_csv("sentimentdataset.csv")

print("Dataset Shape:", df.shape)
print(df.columns)

# Remove unwanted index columns
df = df.drop(columns=['Unnamed: 0', 'Unnamed: 0.1'], errors='ignore')


# ---------------------------------
# 2. Text Cleaning
# ---------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return text

df['CleanText'] = df['Text'].apply(clean_text)


# ---------------------------------
# 3. Features & Target
# ---------------------------------
X = df['CleanText']
y = df['Sentiment']


# ---------------------------------
# 4. Train-Test Split
# ---------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


# ---------------------------------
# 5. TF-IDF Vectorization
# ---------------------------------
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)


# ---------------------------------
# 6. Train Model
# ---------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)


# ---------------------------------
# 7. Model Evaluation
# ---------------------------------
y_pred = model.predict(X_test_tfidf)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# =================================
# VISUALIZATION PART
# =================================

# ---------------------------------
# 8. Sentiment Count Bar Chart
# ---------------------------------
plt.figure(figsize=(8,5))
sns.countplot(x='Sentiment', data=df)
plt.title("Sentiment Distribution")
plt.xticks(rotation=45)
plt.show()


# ---------------------------------
# 9. Circle with Gradient (Donut Chart)
# ---------------------------------
sent_counts = df['Sentiment'].value_counts()

colors = plt.cm.viridis(np.linspace(0, 1, len(sent_counts)))

plt.figure(figsize=(8,8))
plt.pie(
    sent_counts,
    labels=sent_counts.index,
    autopct='%1.1f%%',
    startangle=90,
    colors=colors,
    pctdistance=0.85
)

# Center white circle (donut effect)
centre_circle = plt.Circle((0,0), 0.70, fc='white')
plt.gca().add_artist(centre_circle)

plt.title("Sentiment Analysis – Gradient Circle Chart")
plt.show()


# ---------------------------------
# 10. Sentiment by Platform
# ---------------------------------
plt.figure(figsize=(10,6))
sns.countplot(x='Platform', hue='Sentiment', data=df)
plt.title("Sentiment by Platform")
plt.xticks(rotation=45)
plt.show()


# ---------------------------------
# 11. Predict New Sentence
# ---------------------------------
sample_text = ["This product is amazing and I love it"]
sample_clean = [clean_text(sample_text[0])]
sample_vec = tfidf.transform(sample_clean)

print("\nSample Prediction:", model.predict(sample_vec)[0])
