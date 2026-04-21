import yfinance as yf
import pandas as pd

def get_stock_data(ticker, period="3mo"):
    print(f"Fetching stock data for {ticker}...")
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = df.index.date
    df.index.name = "Date"
    df["Price_Change"] = df["Close"].diff()
    df["Pct_Change"] = df["Close"].pct_change() * 100
    df.dropna(inplace=True)
    print(f"Got {len(df)} days of data!")
    return df

if __name__ == "__main__":
    df = get_stock_data("AAPL")
    print(df.tail(5))
    df.to_csv("stock_data.csv")
    print("Saved to stock_data.csv ✅")