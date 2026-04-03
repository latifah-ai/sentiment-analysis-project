import pandas as pd # pyright: ignore[reportMissingModuleSource]
from sklearn.feature_extraction.text import CountVectorizer # pyright: ignore[reportMissingModuleSource]
from sklearn.model_selection import train_test_split # pyright: ignore[reportMissingModuleSource]
from sklearn.naive_bayes import MultinomialNB # pyright: ignore[reportMissingModuleSource]

data = {
    "text": [
        "I love this product",
        "This is amazing",
        "I hate this",
        "Very bad experience",
        "So happy and satisfied",
        "Worst service ever"
    ],
    "label": [1, 1, 0, 0, 1, 0]
}

df = pd.DataFrame(data)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = MultinomialNB()
model.fit(X_train, y_train)

user_input = input("Enter a sentence: ")
user_vec = vectorizer.transform([user_input])

prediction = model.predict(user_vec)

print("Positive 😊" if prediction[0] == 1 else "Negative 😢")