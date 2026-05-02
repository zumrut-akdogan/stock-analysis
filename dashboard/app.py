# dashboard/app.py
# Tüm analiz modüllerini birleştiren interaktif Plotly Dash dashboard'u.
# Çalıştırmak için: python dashboard/app.py
# Tarayıcıda aç: http://127.0.0.1:8050

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dash
from dash import dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

from data.fetcher import fetch_stock_data, fetch_multiple
from analysis.technical import add_all_indicators, generate_signals, compute_returns
from analysis.ml_model import StockPredictor, build_features, build_target
from portfolio.optimizer import PortfolioOptimizer

#Uygulama Başlatma 
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],   # Koyu tema
    title="Stock Analysis Dashboard",
    suppress_callback_exceptions=True
)

#Layout
app.layout = dbc.Container([

    # Başlık
    dbc.Row([
        dbc.Col(html.H2("📈 Stock Analysis Dashboard", className="text-center text-primary my-3"))
    ]),

    # Sekme Navigasyonu
    dbc.Tabs([

        #SEKMESİ 1: Teknik Analiz
        dbc.Tab(label="📊 Teknik Analiz", tab_id="tab-technical", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Label("Hisse Kodu"),
                    dbc.Input(id="ticker-input", value="AAPL", type="text",
                              placeholder="ör: AAPL, THYAO.IS, BTC-USD"),
                ], width=3),
                dbc.Col([
                    dbc.Label("Periyot"),
                    dcc.Dropdown(
                        id="period-dropdown",
                        options=[
                            {"label": "6 Ay",   "value": "6mo"},
                            {"label": "1 Yıl",  "value": "1y"},
                            {"label": "2 Yıl",  "value": "2y"},
                            {"label": "5 Yıl",  "value": "5y"},
                        ],
                        value="1y", clearable=False
                    )
                ], width=2),
                dbc.Col([
                    dbc.Label("\u00a0"),
                    dbc.Button("🔍 Analiz Et", id="analyze-btn", color="primary",
                               n_clicks=0, className="d-block w-100")
                ], width=2),
            ], className="mt-3 mb-2 g-2"),

            # Yükleniyor spinnerı
            dbc.Spinner([
                html.Div(id="technical-charts")
            ], color="primary"),
        ]),

        #SEKMESİ 2: ML Tahmin
        dbc.Tab(label="🤖 ML Tahmin", tab_id="tab-ml", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Label("Hisse Kodu"),
                    dbc.Input(id="ml-ticker-input", value="AAPL", type="text"),
                ], width=3),
                dbc.Col([
                    dbc.Label("Model"),
                    dcc.Dropdown(
                        id="ml-model-dropdown",
                        options=[
                            {"label": "Random Forest", "value": "random_forest"},
                            {"label": "Gradient Boosting", "value": "gradient_boosting"},
                        ],
                        value="random_forest", clearable=False
                    )
                ], width=3),
                dbc.Col([
                    dbc.Label("\u00a0"),
                    dbc.Button("🚀 Modeli Eğit", id="ml-train-btn", color="success",
                               n_clicks=0, className="d-block w-100")
                ], width=2),
            ], className="mt-3 mb-2 g-2"),

            dbc.Spinner([html.Div(id="ml-charts")], color="success"),
        ]),

        #SEKMESİ 3: Portföy Optimizasyonu
        dbc.Tab(label="💼 Portföy", tab_id="tab-portfolio", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Label("Hisseler (virgülle ayır)"),
                    dbc.Input(id="portfolio-tickers", value="AAPL,MSFT,GOOGL,AMZN,NVDA",
                              type="text"),
                ], width=4),
                dbc.Col([
                    dbc.Label("Strateji"),
                    dcc.Dropdown(
                        id="portfolio-strategy",
                        options=[
                            {"label": "Maksimum Sharpe Ratio", "value": "max_sharpe"},
                            {"label": "Minimum Volatilite",     "value": "min_volatility"},
                        ],
                        value="max_sharpe", clearable=False
                    )
                ], width=3),
                dbc.Col([
                    dbc.Label("Risksiz Faiz (%)"),
                    dbc.Input(id="risk-free-rate", value=5, type="number", min=0, max=50),
                ], width=2),
                dbc.Col([
                    dbc.Label("\u00a0"),
                    dbc.Button("⚡ Optimize Et", id="portfolio-btn", color="warning",
                               n_clicks=0, className="d-block w-100")
                ], width=2),
            ], className="mt-3 mb-2 g-2"),

            dbc.Spinner([html.Div(id="portfolio-charts")], color="warning"),
        ]),
    ], id="main-tabs"),

], fluid=True)


#CALLBACK 1: Teknik Analiz

@app.callback(
    Output("technical-charts", "children"),
    Input("analyze-btn", "n_clicks"),
    State("ticker-input", "value"),
    State("period-dropdown", "value"),
    prevent_initial_call=True
)
def update_technical(n_clicks, ticker, period):
    if not ticker:
        return dbc.Alert("Lütfen hisse kodu girin.", color="danger")

    try:
        df_raw = fetch_stock_data(ticker.strip().upper(), period=period)
        df     = add_all_indicators(df_raw)
        df     = generate_signals(df)
        df     = compute_returns(df)
    except Exception as e:
        return dbc.Alert(f"Veri çekilemedi: {e}", color="danger")

    #Grafik 1: Fiyat + Bollinger Bands + SMA'lar
    fig1 = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.25, 0.20],
        vertical_spacing=0.03,
        subplot_titles=["Fiyat & Göstergeler", "RSI", "MACD"]
    )

    # Candlestick (mum grafiği)
    fig1.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="Fiyat", increasing_line_color="#00cc96", decreasing_line_color="#ef553b"
    ), row=1, col=1)

    # Bollinger Bands
    fig1.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Üst",
                              line=dict(color="rgba(255,165,0,0.5)", dash="dash"), showlegend=False), row=1, col=1)
    fig1.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Alt",
                              fill="tonexty", fillcolor="rgba(255,165,0,0.05)",
                              line=dict(color="rgba(255,165,0,0.5)", dash="dash"), showlegend=False), row=1, col=1)
    fig1.add_trace(go.Scatter(x=df.index, y=df["BB_Middle"], name="BB Orta",
                              line=dict(color="orange", width=1)), row=1, col=1)

    # SMA'lar
    fig1.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                              line=dict(color="#636efa", width=1.5)), row=1, col=1)
    fig1.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                              line=dict(color="#ab63fa", width=1.5)), row=1, col=1)

    # RSI
    fig1.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                              line=dict(color="#19d3f3")), row=2, col=1)
    fig1.add_hline(y=70, line_dash="dash", line_color="red",   row=2, col=1)
    fig1.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    fig1.add_hrect(y0=30, y1=70, fillcolor="rgba(255,255,255,0.03)", row=2, col=1)

    # MACD
    colors_hist = ["#00cc96" if v >= 0 else "#ef553b" for v in df["MACD_Hist"].fillna(0)]
    fig1.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD Hist",
                          marker_color=colors_hist, opacity=0.7), row=3, col=1)
    fig1.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                              line=dict(color="#636efa")), row=3, col=1)
    fig1.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
                              line=dict(color="#ef553b")), row=3, col=1)

    fig1.update_layout(
        template="plotly_dark", height=650,
        title=f"{ticker.upper()} — Teknik Analiz",
        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08)
    )

    #Grafik 2: Kümülatif Getiri
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=df.index, y=df["Cumulative_Return"] * 100,
        fill="tozeroy",
        fillcolor="rgba(99,110,250,0.2)",
        line=dict(color="#636efa"),
        name="Kümülatif Getiri (%)"
    ))
    fig2.update_layout(
        template="plotly_dark", height=300,
        title="Kümülatif Getiri (%)",
        yaxis_title="Getiri (%)"
    )

    return html.Div([
        dcc.Graph(figure=fig1),
        dcc.Graph(figure=fig2),
    ])


#CALLBACK 2: ML Tahmin

@app.callback(
    Output("ml-charts", "children"),
    Input("ml-train-btn", "n_clicks"),
    State("ml-ticker-input", "value"),
    State("ml-model-dropdown", "value"),
    prevent_initial_call=True
)
def update_ml(n_clicks, ticker, model_type):
    if not ticker:
        return dbc.Alert("Lütfen hisse kodu girin.", color="danger")

    try:
        df_raw     = fetch_stock_data(ticker.strip().upper(), period="3y")
        df         = add_all_indicators(df_raw)
        df         = compute_returns(df)

        features   = build_features(df)
        target     = build_target(df, horizon=1, threshold=0.005)

        predictor  = StockPredictor(model_type=model_type)
        predictor.train(features, target)
        eval_result = predictor.evaluate(features, target)

        # Feature importance
        fi = predictor.feature_importance()

    except Exception as e:
        return dbc.Alert(f"Model hatası: {e}", color="danger")

    #Feature Importance grafiği
    fig_fi = go.Figure(go.Bar(
        x=fi.values[:12], y=fi.index[:12],
        orientation="h",
        marker_color=px.colors.sequential.Teal
    ))
    fig_fi.update_layout(
        template="plotly_dark", height=400,
        title="Feature Importance (İlk 12)",
        xaxis_title="Önem Skoru", yaxis_autorange="reversed"
    )

    #Confusion Matrix
    cm = eval_result["confusion_matrix"]
    labels = ["SELL", "HOLD", "BUY"]
    fig_cm = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale="Blues",
        text=cm, texttemplate="%{text}",
        showscale=False
    ))
    fig_cm.update_layout(
        template="plotly_dark", height=350,
        title="Confusion Matrix (Test Seti)",
        xaxis_title="Tahmin", yaxis_title="Gerçek"
    )

    #Metrik Kartları
    report = eval_result["report"]
    cards = dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H6("Doğruluk", className="card-title"),
                html.H4(f"%{report['accuracy']*100:.1f}", className="text-success")
            ])
        ]), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H6("BUY Precision", className="card-title"),
                html.H4(f"%{report['BUY']['precision']*100:.1f}", className="text-info")
            ])
        ]), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H6("BUY Recall", className="card-title"),
                html.H4(f"%{report['BUY']['recall']*100:.1f}", className="text-warning")
            ])
        ]), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H6("Test Örnek Sayısı", className="card-title"),
                html.H4(str(eval_result["test_size"]), className="text-light")
            ])
        ]), width=3),
    ], className="mb-3")

    return html.Div([
        cards,
        dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_fi), width=7),
            dbc.Col(dcc.Graph(figure=fig_cm), width=5),
        ])
    ])


#CALLBACK 3: Portföy Optimizasyonu

@app.callback(
    Output("portfolio-charts", "children"),
    Input("portfolio-btn", "n_clicks"),
    State("portfolio-tickers", "value"),
    State("portfolio-strategy", "value"),
    State("risk-free-rate", "value"),
    prevent_initial_call=True
)
def update_portfolio(n_clicks, tickers_str, strategy, rfr):
    if not tickers_str:
        return dbc.Alert("Lütfen hisse kodları girin.", color="danger")

    tickers = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]
    if len(tickers) < 2:
        return dbc.Alert("En az 2 hisse girin.", color="warning")

    try:
        price_data = fetch_multiple(tickers, period="2y")
        if len(price_data) < 2:
            return dbc.Alert("Yeterli veri çekilemedi.", color="danger")

        optimizer = PortfolioOptimizer(price_data, risk_free_rate=float(rfr) / 100)
        optimizer.fit()
        opt_result = optimizer.optimize(strategy=strategy)
        ef_df      = optimizer.efficient_frontier(n_points=150)
        corr_df    = optimizer.correlation_matrix()
        ind_stats  = optimizer.individual_stats()

    except Exception as e:
        return dbc.Alert(f"Optimizasyon hatası: {e}", color="danger")

    available_tickers = list(price_data.keys())

    #Pasta Grafik: Optimal Ağırlıklar
    weights = {t: opt_result[t] for t in available_tickers if t in opt_result}
    fig_pie = go.Figure(go.Pie(
        labels=list(weights.keys()),
        values=list(weights.values()),
        hole=0.4,
        textinfo="label+percent"
    ))
    fig_pie.update_layout(
        template="plotly_dark", height=380,
        title=f"Optimal Portföy ({strategy})"
    )

    #Verimli Sınır Grafiği
    fig_ef = go.Figure()
    if not ef_df.empty:
        fig_ef.add_trace(go.Scatter(
            x=ef_df["volatility"] * 100, y=ef_df["return"] * 100,
            mode="lines", line=dict(color="#636efa", width=2),
            name="Verimli Sınır"
        ))

    # Bireysel hisseler
    for t in available_tickers:
        if t in ind_stats.index:
            s = ind_stats.loc[t]
            fig_ef.add_trace(go.Scatter(
                x=[s["Yıllık Volatilite"]], y=[s["Yıllık Getiri"]],
                mode="markers+text",
                text=[t], textposition="top center",
                marker=dict(size=10), name=t
            ))

    # Optimal nokta
    fig_ef.add_trace(go.Scatter(
        x=[opt_result["annual_volatility"] * 100],
        y=[opt_result["annual_return"] * 100],
        mode="markers", marker=dict(size=16, color="gold", symbol="star"),
        name=f"Optimal (Sharpe: {opt_result['sharpe_ratio']:.2f})"
    ))

    fig_ef.update_layout(
        template="plotly_dark", height=400,
        title="Verimli Sınır (Risk-Getiri)",
        xaxis_title="Volatilite (%)", yaxis_title="Beklenen Getiri (%)"
    )

    #Korelasyon Isı Haritası
    fig_corr = go.Figure(go.Heatmap(
        z=corr_df.values,
        x=corr_df.columns,
        y=corr_df.index,
        colorscale="RdBu",
        zmid=0,
        text=corr_df.round(2).values,
        texttemplate="%{text}"
    ))
    fig_corr.update_layout(
        template="plotly_dark", height=380,
        title="Korelasyon Matrisi"
    )

    #Özet Kart
    summary_card = dbc.Card(dbc.CardBody([
        html.H5("Portföy Özeti", className="text-warning"),
        dbc.Row([
            dbc.Col(html.P(f"Yıllık Getiri: %{opt_result['annual_return']*100:.2f}", className="text-success")),
            dbc.Col(html.P(f"Volatilite: %{opt_result['annual_volatility']*100:.2f}", className="text-danger")),
            dbc.Col(html.P(f"Sharpe Ratio: {opt_result['sharpe_ratio']:.3f}", className="text-info")),
        ])
    ]), className="mb-3 border-warning")

    return html.Div([
        summary_card,
        dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_pie), width=5),
            dbc.Col(dcc.Graph(figure=fig_ef),  width=7),
        ]),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_corr), width=12),
        ]),
    ])


#Uygulama Başlatma

if __name__ == "__main__":
    print("\n🚀 Dashboard başlatılıyor...")
    print("   Tarayıcıda aç: http://127.0.0.1:8050\n")
    app.run(debug=True, port=8050)
