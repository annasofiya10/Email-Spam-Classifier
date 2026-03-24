import pandas as pd
import re
import string
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()
    return text

df['message'] = df['message'].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

model = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.7)),
    ('nb', MultinomialNB())
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

test_emails = [
    "Congratulations! You've won a free ticket. Click now!",
    "Hey, are we still meeting tomorrow?",
    "URGENT! Claim your reward now!!!",
    "Please find the attached report."
]

predictions = model.predict(test_emails)

for email, pred in zip(test_emails, predictions):
    print(email)
    print("Spam" if pred == 1 else "Not Spam")

joblib.dump(model, 'spam_classifier_model.pkl')

loaded_model = joblib.load('spam_classifier_model.pkl')

sample = ["You have won $1000 cash prize!"]
result = loaded_model.predict(sample)

print("Spam" if result[0] == 1 else "Not Spam")
