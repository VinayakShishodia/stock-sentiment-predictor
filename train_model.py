import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

def train():
    print("Loading data...")
    df = pd.read_csv("final_data.csv")

    features = ["Close", "Volume", "Price_Change", 
                "Pct_Change", "MA7", "MA30", "Avg_Sentiment"]
    target = "Target"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nDetailed Report:")
    print(classification_report(y_test, predictions, 
          target_names=["DOWN", "UP"]))

    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("\nModel saved as model.pkl ✅")

if __name__ == "__main__":
    train()
    