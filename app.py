import streamlit as st
import pandas as pd
import yfinance as yf
import pickle
import nltk
nltk.download('vader_lexicon', quiet=True)
from newsapi import NewsApiClient
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from datetime import datetime, timedelta

API_KEY = "1c3dfc84e96943cc91f31aec1bfa2bcd"

st.set_page_config(
    page_title="Stock Sentiment Predictor",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Sentiment & Price Predictor")
st.markdown("Enter a stock ticker to get sentiment analysis and price prediction")

ticker = st.text_input("Enter Stock Ticker", value="AAPL").upper()

if st.button("Analyse Stock"):

    with st.spinner("Fetching data..."):

        # --- fetch stock data ---
        stock = yf.Ticker(ticker)
        df = stock.history(period="3mo")
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.index = df.index.date
        df["Price_Change"] = df["Close"].diff()
        df["Pct_Change"]   = df["Close"].pct_change() * 100
        df["MA7"]          = df["Close"].rolling(7).mean()
        df["MA30"]         = df["Close"].rolling(30).mean()
        df.dropna(inplace=True)

        # --- fetch news ---
        newsapi = NewsApiClient(api_key=API_KEY)
        from_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        articles = newsapi.get_everything(
            q=f"{ticker} stock",
            from_param=from_date,
            language="en",
            sort_by="publishedAt",
            page_size=10
        )
        news_records = []
        for article in articles["articles"]:
            news_records.append({
                "Date":     article["publishedAt"][:10],
                "Headline": article["title"],
                "Source":   article["source"]["name"]
            })
        news_df = pd.DataFrame(news_records)

        # --- sentiment ---
        sia = SentimentIntensityAnalyzer()
        news_df["Score"] = news_df["Headline"].apply(
            lambda x: sia.polarity_scores(str(x))["compound"]
        )
        news_df["Label"] = news_df["Score"].apply(
            lambda x: "🟢 Positive" if x >= 0.05 
                      else ("🔴 Negative" if x <= -0.05 else "🟡 Neutral")
        )
        avg_sentiment = news_df["Score"].mean()

        # --- prediction ---
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)

        latest = df.iloc[-1]
        features = [[
            latest["Close"],
            latest["Volume"],
            latest["Price_Change"],
            latest["Pct_Change"],
            latest["MA7"],
            latest["MA30"],
            avg_sentiment
        ]]
        prediction    = model.predict(features)[0]
        confidence    = model.predict_proba(features)[0]
        conf_percent  = round(max(confidence) * 100, 1)

    # --- layout ---
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Price",  f"${latest['Close']:.2f}")
    col2.metric("Today's Change", f"{latest['Pct_Change']:.2f}%")
    col3.metric("Avg Sentiment",  f"{avg_sentiment:.2f}")

    st.markdown("---")

    # --- prediction box ---
    if prediction == 1:
        st.success(f"## Prediction: ⬆️ UP   ({conf_percent}% confidence)")
    else:
        st.error(f"## Prediction: ⬇️ DOWN   ({conf_percent}% confidence)")

    st.markdown("---")

    # --- stock chart ---
    st.subheader("📊 Stock Price — Last 3 Months")
    st.line_chart(df["Close"])

    # --- sentiment chart ---
    st.subheader("💬 Sentiment Trend")
    st.line_chart(
        news_df.set_index("Date")["Score"].sort_index()
    )

    st.markdown("---")

    # --- news table ---
    st.subheader("📰 Latest News Headlines")
    for _, row in news_df.iterrows():
        st.markdown(
            f"**{row['Label']}** &nbsp; {row['Headline']}  "
            f"<span style='color:gray;font-size:12px'>{row['Source']} · {row['Date']}</span>",
            unsafe_allow_html=True
        )
        st.markdown("---")