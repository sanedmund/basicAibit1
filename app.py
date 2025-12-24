import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# 페이지 설정
st.set_page_config(page_title="빗썸 AI 추천 분석기", layout="wide")

# --- 데이터 함수 ---
@st.cache_data(ttl=600)
def get_all_tickers():
    url = "https://api.bithumb.com/public/ticker/ALL_KRW"
    res = requests.get(url).json()
    if res['status'] == '0000':
        return res['data']
    return {}

def load_candle_data(ticker):
    url = f"https://api.bithumb.com/public/candlestick/{ticker}_KRW/24h"
    res = requests.get(url).json()
    if res['status'] == '0000':
        df = pd.DataFrame(res['data'], columns=['Time', 'Open', 'Close', 'High', 'Low', 'Volume'])
        df['Time'] = pd.to_datetime(df['Time'], unit='ms')
        df[['Open', 'Close', 'High', 'Low', 'Volume']] = df[['Open', 'Close', 'High', 'Low', 'Volume']].apply(pd.to_numeric)
        df.set_index('Time', inplace=True)
        return df
    return pd.DataFrame()

# --- 화면 구성 ---
st.title("💰 빗썸 실시간 매수 추천 & 확률 분석")

# 1. 추천 섹션 (상단)
st.subheader("🔥 현재 매수 추천 TOP 5")
all_data = get_all_tickers()
recom_list = []

for ticker, info in all_data.items():
    if ticker == 'date' or not isinstance(info, dict): continue
    try:
        acc_value = float(info['acc_trade_value_24H'])
        fluctate = float(info['fluctate_rate_24H'])
        # 추천 로직: 거래대금이 높고 변동성이 안정적인 코인 점수화
        score = (acc_value / 10**10) - abs(fluctate - 2)
        recom_list.append({'ticker': ticker, 'score': score, 'price': info['closing_price'], 'change': fluctate})
    except: continue

recom_df = pd.DataFrame(recom_list).sort_values(by='score', ascending=False).head(5)

cols = st.columns(5)
for i, (idx, row) in enumerate(recom_df.iterrows()):
    with cols[i]:
        st.metric(row['ticker'], f"{float(row['price']):,}원", f"{row['change']}%")
        if st.button(f"{row['ticker']} 분석", key=f"btn_{row['ticker']}"):
            st.session_state.selected_ticker = row['ticker']

st.divider()

# 2. 개별 분석 섹션
if 'selected_ticker' not in st.session_state:
    st.session_state.selected_ticker = 'BTC'

ticker_list = [k for k in all_data.keys() if k != 'date' and isinstance(all_data[k], dict)]
selected_coin = st.sidebar.selectbox("코인 직접 검색", ticker_list, index=ticker_list.index(st.session_state.selected_ticker))

df = load_candle_data(selected_coin)

if not df.empty:
    last_price = df['Close'].iloc[-1]
    
    # RSI 계산
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rsi = 100 - (100 / (1 + (gain / loss))).iloc[-1]

    # 몬테카를로 예측
    returns = df['Close'].pct_change().dropna()
    sim_days = 30
    simulations = 200
    results = np.zeros((sim_days, simulations))
    for i in range(simulations):
        prices = [last_price]
        for _ in range(sim_days-1):
            prices.append(prices[-1] * (1 + np.random.normal(returns.mean(), returns.std())))
        results[:, i] = prices
    
    up_prob = (results[-1, :] > last_price).sum() / simulations * 100

    # 결과 표시
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("현재가", f"{int(last_price):,}원")
    col_b.metric("RSI (심리도)", f"{rsi:.2f}")
    col_c.metric("30일 뒤 상승 확률", f"{up_prob:.1f}%")

    # 그래프
    fig = go.Figure()
    for i in range(min(15, simulations)):
        fig.add_trace(go.Scatter(y=results[:, i], mode='lines', line=dict(width=1), opacity=0.3))
    fig.update_layout(title=f"{selected_coin} 30일 가격 예측 시나리오", xaxis_title="일수", yaxis_title="가격(KRW)")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.error("데이터 로드 실패")