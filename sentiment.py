import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

def analyze_sentiment(df):
    print("Analyzing sentiment of headlines...")
    sia = SentimentIntensityAnalyzer()

    scores = []
    labels = []

    for headline in df["Headline"]:
        score = sia.polarity_scores(str(headline))
        compound = score["compound"]
        scores.append(compound)

        if compound >= 0.05:
            labels.append("Positive")
        elif compound <= -0.05:
            labels.append("Negative")
        else:
            labels.append("Neutral")

    df["Sentiment_Score"] = scores
    df["Sentiment_Label"] = labels

    print(f"Done! Results:")
    print(f"  Positive: {labels.count('Positive')}")
    print(f"  Neutral:  {labels.count('Neutral')}")
    print(f"  Negative: {labels.count('Negative')}")
    return df

if __name__ == "__main__":
    df = pd.read_csv("news_data.csv")
    df = analyze_sentiment(df)
    print("\nSample results:")
    print(df[["Date", "Headline", "Sentiment_Score", "Sentiment_Label"]].head(10))
    df.to_csv("news_sentiment.csv", index=False)
    print("\nSaved to news_sentiment.csv ✅")