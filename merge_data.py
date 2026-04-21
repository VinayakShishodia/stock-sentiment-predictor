import pandas as pd

def merge_data():
    print("Merging stock and sentiment data...")

    stock = pd.read_csv("stock_data.csv")
    news = pd.read_csv("news_sentiment.csv")

    stock["Date"] = pd.to_datetime(stock["Date"])
    news["Date"] = pd.to_datetime(news["Date"])

    daily_sentiment = news.groupby("Date")["Sentiment_Score"].mean().reset_index()
    daily_sentiment.columns = ["Date", "Avg_Sentiment"]

    merged = pd.merge(stock, daily_sentiment, on="Date", how="left")
    merged["Avg_Sentiment"].fillna(0, inplace=True)

    merged["MA7"]  = merged["Close"].rolling(window=7).mean()
    merged["MA30"] = merged["Close"].rolling(window=30).mean()

    merged["Target"] = (merged["Close"].shift(-1) > merged["Close"]).astype(int)

    merged.dropna(inplace=True)
    merged.to_csv("final_data.csv", index=False)
    print(f"Merged dataset has {len(merged)} rows ✅")
    print(merged.tail(5))

if __name__ == "__main__":
    merge_data()
    