
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("news_data.csv")

# Input and output
X = data["text"]
y = data["label"]

# Convert text into numerical features
vectorizer = TfidfVectorizer(stop_words="english")
X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train model
model = PassiveAggressiveClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy * 100, "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Test with sample news
sample_news = [
    "Scientists publish a new research study on solar energy."
]

sample_vector = vectorizer.transform(sample_news)
result = model.predict(sample_vector)

print("\nSample News Prediction:", result[0])

# Plot results
plt.figure(figsize=(6, 4))
data["label"].value_counts().plot(kind="bar")
plt.title("Fake News Dataset Distribution")
plt.xlabel("News Label")
plt.ylabel("Number of Articles")
plt.tight_layout()

plt.savefig("news_distribution.png")
plt.show()
