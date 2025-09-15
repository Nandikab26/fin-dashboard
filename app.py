import os
import yfinance as yf
import plotly.graph_objs as go
from dash import Dash, dcc, html, Input, Output
from plotly.subplots import make_subplots
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import requests
from textblob import TextBlob

# Initialize Dash app
app = Dash(__name__)
server = app.server   # expose Flask server for gunicorn
app.title = "Financial Dashboard"

# Load API key from environment (don’t hardcode)
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")

# Tickers
TICKERS = ["AAPL", "MSFT", "TSLA", "GOOG", "AMZN", "BTC-USD", "ETH-USD", "EURUSD=X"]

# Layout
app.layout = html.Div(
    style={
        "backgroundColor": "#0d1117",
        "color": "#c0ffc0",
        "padding": "20px",
        "fontFamily": "Arial, sans-serif",
        "minHeight": "100vh"
    },
    children=[
        html.H1(
            "💹 Financial Data Dashboard",
            style={
                "textAlign": "center",
                "marginBottom": "50px",
                "color": "#39ff14",
                "fontSize": "4vw"  # scales with screen width
            }
        ),

        # Flex container for dropdown & chart
        html.Div(
            style={
                "display": "flex",
                "flexDirection": "column",
                "gap": "40px",
                "flexWrap": "wrap",
                "marginBottom": "50px",
                "justifyContent": "center"
            },
            children=[
                html.Div(
                    style={
                        "flex": "1 1 400px",
                        "minWidth": "300px",
                        "backgroundColor": "#111827",
                        "padding": "30px",
                        "borderRadius": "20px",
                        "boxShadow": "0 6px 12px rgba(0,255,50,0.3)"
                    },
                    children=[
                        html.Label(
                            "Select Asset:",
                            style={"fontWeight": "bold", "color": "#39ff14", "fontSize": "40px"}
                        ),
                        dcc.Dropdown(
                            id="ticker-dropdown",
                            options=[{"label": t, "value": t} for t in TICKERS],
                            value="AAPL",
                            style={
                                "backgroundColor": "#1c1c2f",
                                "color": "#c0ffc0",
                                "fontSize": "36px",
                                "height": "60px",    # taller dropdown
                                "minWidth": "350px"
                            },
                            optionHeight=60
                        ),
                        html.Br(),
                        dcc.Checklist(
                            id="forecast-toggle",
                            options=[{"label": " Show 30-day Forecast", "value": "forecast"}],
                            value=[],
                            style={"color": "#c0ffc0", "fontSize": "32px"}
                        )
                    ]
                ),

                dcc.Graph(
                    id="price-chart",
                    style={
                        "width": "100%",
                        "height": "80vh",  # responsive height
                        "borderRadius": "20px",
                        "boxShadow": "0 8px 20px rgba(0,255,50,0.3)"
                    },
                    config={"responsive": True}
                )
            ]
        ),

        html.Div(
            id="news-container",
            style={
                "marginTop": "50px",
                "width": "100%",
                "backgroundColor": "#111827",
                "padding": "30px",
                "borderRadius": "20px",
                "boxShadow": "0 8px 20px rgba(0,255,50,0.3)",
                "fontSize": "32px"
            }
        )
    ]
)

# Callbacks
@app.callback(
    [Output("price-chart", "figure"),
     Output("news-container", "children")],
    [Input("ticker-dropdown", "value"),
     Input("forecast-toggle", "value")]
)
def update_dashboard(selected_ticker, forecast_toggle):
    data = yf.download(selected_ticker, period="1y", interval="1d")
    data["SMA_20"] = data["Close"].rolling(window=20).mean()
    data["EMA_20"] = data["Close"].ewm(span=20, adjust=False).mean()
    fig = make_price_volume_chart(data, selected_ticker)

    if "forecast" in forecast_toggle:
        forecast_trace = make_forecast(data, steps=30)
        fig.add_trace(forecast_trace, row=1, col=1)

    news_items = fetch_news(selected_ticker)
    news_divs = []
    for item in news_items[:10]:
        headline = item["title"]
        url = item["url"]
        sentiment = TextBlob(headline).sentiment.polarity

        if sentiment > 0:
            color = "#00ff00"
        elif sentiment < 0:
            color = "#ff4d4d"
        else:
            color = "#c0ffc0"

        news_divs.append(
            html.Div([
                html.P(headline, style={
                    "color": color,
                    "fontWeight": "bold",
                    "fontSize": "36px",
                    "margin": "0 0 10px 0"
                }),
                html.A("Read more", href=url, target="_blank",
                       style={
                           "color": "#39ff14",
                           "textDecoration": "none",
                           "fontSize": "32px"
                       })
            ], style={
                "padding": "20px",
                "marginBottom": "25px",
                "backgroundColor": "#1c1c2f",
                "borderRadius": "15px",
                "boxShadow": "0 6px 15px rgba(0,255,50,0.2)"
            })
        )

    return fig, news_divs

# Helper functions
def make_price_volume_chart(data, ticker):
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.80, 0.20],
        vertical_spacing=0.05,
        subplot_titles=(f"{ticker} Price with SMA & EMA", "Volume")
    )

    fig.add_trace(go.Candlestick(
        x=data.index, open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"], name="Candlestick"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=data.index, y=data["SMA_20"], mode="lines",
                             line=dict(color="orange", width=4), name="SMA (20)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["EMA_20"], mode="lines",
                             line=dict(color="cyan", width=4, dash="dot"), name="EMA (20)"), row=1, col=1)

    fig.add_trace(go.Bar(x=data.index, y=data["Volume"], marker_color="#39ff14", name="Volume"), row=2, col=1)

    y_min = data['Close'].min() * 0.98
    y_max = data['Close'].max() * 1.02
    fig.update_yaxes(range=[y_min, y_max], row=1, col=1)

    fig.update_layout(
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=1000,
        plot_bgcolor="#0d1117",
        paper_bgcolor="#0d1117",
        font=dict(color="#c0ffc0", size=32),
        xaxis=dict(title="Date", title_font=dict(size=32), tickfont=dict(size=28)),
        xaxis2=dict(title="Date", title_font=dict(size=32), tickfont=dict(size=28)),
        yaxis2=dict(title="Volume", title_font=dict(size=32), tickfont=dict(size=28)),
        legend=dict(font=dict(size=30)),
        title_font=dict(size=36),
        margin=dict(t=50, b=0)
    )
    return fig

def make_forecast(data, steps=30):
    close_prices = data["Close"].dropna()
    try:
        model = ARIMA(close_prices, order=(5, 1, 0))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=steps)
        future_dates = pd.date_range(start=close_prices.index[-1], periods=steps + 1, freq="B")[1:]

        return go.Scatter(x=future_dates, y=forecast, mode="lines",
                          line=dict(color="#ff4d4d", dash="dash", width=4), name="Forecast (30 days)")
    except Exception as e:
        print("Forecasting error:", e)
        return go.Scatter()

def fetch_news(ticker):
    if not NEWS_API_KEY:
        return []
    query = ticker
    if "USD" in ticker or "EUR" in ticker:
        query = ticker.replace("=X","")
    elif "BTC" in ticker or "ETH" in ticker:
        query = "Bitcoin OR Ethereum"
    url = f"https://newsapi.org/v2/everything?q={query}&language=en&sortBy=publishedAt&apiKey={NEWS_API_KEY}"
    try:
        resp = requests.get(url).json()
        return resp.get("articles", [])
    except:
        return []

# Run app (local dev only, in production gunicorn is used)
if __name__ == "__main__":
    app.run_server(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8050)))
