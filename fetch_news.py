from newsapi import NewsApiClient
import pandas as pd
from datetime import datetime, timedelta

API_KEY = "1c3dfc84e96943cc91f31aec1bfa2bcd"   # 👈 replace this with your key

def get_news(query, days=30):
    print(f"Fetching news for '{query}'...")
    newsapi = NewsApiClient(api_key=API_KEY)
    from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    articles = newsapi.get_everything(
        q=query,
        from_param=from_date,
        language="en",
        sort_by="publishedAt",
        page_size=100
    )

    records = []
    for article in articles["articles"]:
        records.append({
            "Date": article["publishedAt"][:10],
            "Headline": article["title"],
            "Source": article["source"]["name"]
        })

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Got {len(df)} news articles!")
    return df

if __name__ == "__main__":
    df = get_news("Apple AAPL stock")
    print(df.head(5))
    df.to_csv("news_data.csv", index=False)
    print("Saved to news_data.csv ✅")