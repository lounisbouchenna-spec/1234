import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import feedparser
import requests
from agents_vocaux import run_investment_committee, speech_to_text, text_to_speech

st.set_page_config(page_title="Terminal Pro Marchés - Institutionnel", layout="wide")
st.title("🏛️ Terminal Pro d'Analyse des Marchés (Multi-Piliers & Agents Vocaux)")

DEFAULTS_SENTIMENT = {
    "pmi_global": 50.2,
    "cape_shiller": 35.0,
    "buffett_ind": 195,
    "put_call": 0.85,
    "aaii_sentiment": "Neutre",
    "capitulation_ms": False,
}

# ==========================================
# BARRE LATÉRALE : API, ACTIF, SENTIMENT & VOIX
# ==========================================
st.sidebar.header("⚙️ Trio IA 100 % Gratuit")
groq_api_key = st.sidebar.text_input("1. Clé Groq (Prioritaire + Voix Whisper)", type="password")
gemini_api_key = st.sidebar.text_input("2. Clé Gemini (Renfort 1)", type="password")
openrouter_api_key = st.sidebar.text_input("3. Clé OpenRouter (Renfort 2)", type="password")
st.sidebar.markdown("[Groq](https://groq.com) | [Gemini](https://google.dev) | [OpenRouter](https://openrouter.ai)")

st.sidebar.divider()
st.sidebar.subheader("🎙️ Réglages Vocaux des Agents")
voix_ia = st.sidebar.selectbox(
    "Voix du Gérant IA",
    [
        "fr-FR-HenriNeural (Homme - Posé)",
        "fr-FR-DeniseNeural (Femme - Dynamique)",
        "fr-FR-RemyMultilingualNeural (Homme - Expressif)",
    ],
)
voice_code = voix_ia.split(" ")[0]

st.sidebar.divider()
st.sidebar.subheader("🔍 Actif personnalisé")
custom_ticker = st.sidebar.text_input("Ticker Yahoo Finance (ex: NVDA, MC.PA, BTC-USD)", value="NVDA").strip().upper()

st.sidebar.divider()
st.sidebar.subheader("🧭 Données Sentiment & Valo (Injectées)")

if st.sidebar.button("↺ Réinitialiser les valeurs de référence"):
    for k, v in DEFAULTS_SENTIMENT.items():
        st.session_state[k] = v
    st.rerun()

pmi_global = st.sidebar.slider("PMI Manufacturier Mondial", 40.0, 60.0, DEFAULTS_SENTIMENT["pmi_global"], 0.1, key="pmi_global")
cape_shiller = st.sidebar.number_input("CAPE de Shiller (S&P 500)", value=DEFAULTS_SENTIMENT["cape_shiller"], step=0.5, key="cape_shiller")
buffett_ind = st.sidebar.number_input("Indicateur de Buffett (%)", value=DEFAULTS_SENTIMENT["buffett_ind"], step=5, key="buffett_ind")
put_call = st.sidebar.slider("Ratio Put/Call (CBOE)", 0.40, 1.50, DEFAULTS_SENTIMENT["put_call"], 0.05, key="put_call")
aaii_sentiment = st.sidebar.selectbox(
    "Enquête AAII / Sentix",
    ["Neutre", "Euphorie extrême (>50% Bulls)", "Panique extrême (>50% Bears)"],
    key="aaii_sentiment",
)
capitulation_ms = st.sidebar.checkbox("Signal de Capitulation extrême actif", key="capitulation_ms")
# ==========================================
# FONCTIONS DE DONNÉES & CALCULS TECHNIQUES
# ==========================================
@st.cache_data(ttl=600)
def get_market_data(ticker, period="3y"):
    if not ticker:
        return None
    try:
        df = yf.Ticker(ticker).history(period=period)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    df = df.dropna(subset=["Close"])
    if len(df) < 60:
        return None

    close, high, low = df["Close"], df["High"], df["Low"]

    # Moyennes Mobiles
    df["MM20"] = close.rolling(20).mean()
    df["MM50"] = close.rolling(50).mean()
    df["MM100"] = close.rolling(100).mean()
    df["MM200"] = close.rolling(200).mean()
    df["EMA21"] = close.ewm(span=21, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean().replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + (gain / loss)))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # Stochastique
    low14, high14 = low.rolling(14).min(), high.rolling(14).max()
    df["Stoch_K"] = 100 * ((close - low14) / (high14 - low14).replace(0, np.nan))
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    # Bandes de Bollinger
    std20 = close.rolling(20).std()
    df["BB_Upper"] = df["MM20"] + (std20 * 2)
    df["BB_Lower"] = df["MM20"] - (std20 * 2)
    df["BB_Width"] = ((df["BB_Upper"] - df["BB_Lower"]) / df["MM20"].replace(0, np.nan)) * 100

    # ATR & ADX
    tr = pd.concat([high - low, abs(high - close.shift()), abs(low - close.shift())], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()

    up_move, down_move = high - high.shift(), low.shift() - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14).mean() / df["ATR"].replace(0, np.nan))
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14).mean() / df["ATR"].replace(0, np.nan))
    df["ADX"] = (100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)).ewm(alpha=1 / 14).mean()

    # Ichimoku
    df["Tenkan"] = (high.rolling(9).max() + low.rolling(9).min()) / 2
    df["Kijun"] = (high.rolling(26).max() + low.rolling(26).min()) / 2
    df["Senkou_A"] = ((df["Tenkan"] + df["Kijun"]) / 2).shift(26)
    df["Senkou_B"] = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)

    # Momentum & Coppock
    df["Momentum_10"] = close - close.shift(10)
    monthly_close = close.resample("ME").last()
    roc14 = monthly_close.pct_change(14) * 100
    roc11 = monthly_close.pct_change(11) * 100
    weights = np.arange(1, 11)
    coppock_m = (roc14 + roc11).rolling(10).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)
    df["Coppock"] = coppock_m.reindex(df.index, method="ffill")

    # Quantitatif & Risque
    df["Z_Score"] = (close - df["MM50"]) / close.rolling(50).std().replace(0, np.nan)
    daily_ret = close.pct_change()
    df["Vol_Realisee"] = daily_ret.rolling(20).std() * np.sqrt(252) * 100
    df["Drawdown"] = ((close - close.cummax()) / close.cummax().replace(0, np.nan)) * 100
    df["Sharpe_1Y"] = ((daily_ret.rolling(252).mean() * 252) - 0.04) / (
        daily_ret.rolling(252).std().replace(0, np.nan) * np.sqrt(252)
    )
    return df


@st.cache_data(ttl=900)
def get_news():
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MarketTerminalBot/1.0)"}
    urls = [
        "https://google.com",
        "https://google.com",
        "https://google.com",
    ]
    titres = []
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            feed = feedparser.parse(resp.content)
            for entry in feed.entries[:6]:
                titres.append(f"{entry.title} ({entry.get('source', {}).get('title', 'Actu')})")
        except Exception:
            continue
    return list(dict.fromkeys(titres))


def compute_global_score(df, sentiment_dict):
    """Calcule un score institutionnel sur 100."""
    score = 50
    if df is not None and not df.empty:
        last = df.iloc[-1]
        if last["Close"] > last["MM200"]:
            score += 10
        if last["Close"] > last["MM50"]:
            score += 5
        if 45 <= last["RSI"] <= 68:
            score += 8
        elif last["RSI"] > 75:
            score -= 8
        if last["MACD"] > last["MACD_Signal"]:
            score += 7

    if sentiment_dict["pmi_global"] >= 50.0:
        score += 5
    else:
        score -= 5

    if sentiment_dict["cape_shiller"] > 32:
        score -= 6
    if sentiment_dict["buffett_ind"] > 180:
        score -= 6
    if sentiment_dict["capitulation_ms"] or "Panique" in sentiment_dict["aaii_sentiment"]:
        score += 10
    elif "Euphorie" in sentiment_dict["aaii_sentiment"]:
        score -= 10

    return max(0, min(100, int(score)))
# Chargement initial
df_asset = get_market_data(custom_ticker)
news_items = get_news()
sentiment_state = {
    "pmi_global": pmi_global,
    "cape_shiller": cape_shiller,
    "buffett_ind": buffett_ind,
    "put_call": put_call,
    "aaii_sentiment": aaii_sentiment,
    "capitulation_ms": capitulation_ms,
}
score_global = compute_global_score(df_asset, sentiment_state)

# ==========================================
# INTERFACE À 5 ONGLETS
# ==========================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎙️ Comité Agents IA (Vocal)",
    "📈 Analyse Technique & Ichimoku",
    "📊 Quantitatif & Risque",
    "🧭 Macro, Valo & Sentiment",
    "📰 Flux Actualités Marchés",
])

# ------------------------------------------
# ONGLET 1 : COMITÉ MULTI-AGENTS VOCAL
# ------------------------------------------
with tab1:
    st.subheader(f"🤖 Comité d'Investissement Multi-Agents — Actif : {custom_ticker}")
    st.caption("Posez votre question à la voix ou à l'écrit. Les 4 agents analysent les données en direct et vous répondent oralement.")

    col_voice, col_text = st.columns(2)
    with col_voice:
        audio_prompt = st.audio_input("🎤 Parlez au Comité IA")
    with col_text:
        text_prompt = st.text_input(
            "⌨️ Ou écrivez votre question :",
            placeholder=f"Ex: Quel est ton diagnostic complet sur {custom_ticker} vu le contexte macro actuel ?",
        )
        run_btn = st.button("🚀 Lancer la délibération du Comité", type="primary")

    question_finale = None

    if audio_prompt is not None:
        with st.spinner("🎧 Transcription vocale en cours..."):
            transcribed = speech_to_text(audio_prompt.getvalue(), groq_api_key, gemini_api_key)
            if transcribed:
                st.info(f"🗣️ **Vous avez dit :** « {transcribed} »")
                question_finale = transcribed
            else:
                st.error("Impossible de transcrire l'audio. Vérifiez votre clé Groq ou Gemini.")

    if run_btn and text_prompt.strip():
        question_finale = text_prompt.strip()

    if question_finale:
        keys_dict = {"groq": groq_api_key, "gemini": gemini_api_key, "openrouter": openrouter_api_key}
        with st.spinner("🧠 Délibération des 4 agents (Quant → Macro → Risk Manager → Gérant)..."):
            resultat = run_investment_committee(
                question_finale, custom_ticker, df_asset, sentiment_state, news_items, keys_dict
            )

        # Synthèse vocale automatique
        with st.spinner("🔊 Génération de la réponse vocale du Gérant..."):
            try:
                audio_reply = text_to_speech(resultat["oral"], voice=voice_code)
                st.audio(audio_reply, format="audio/mp3", autoplay=True)
            except Exception as e:
                st.warning(f"Synthèse vocale indisponible ({e}), affichage texte uniquement.")

        # Affichage de la décision du Gérant
        st.success(f"### 👔 Décision du Gérant de Portefeuille *(via {resultat['source_pm']})*")
        st.markdown(resultat["ecrit"])

        st.divider()
        st.markdown("#### 🔍 Détail des débats internes du Comité")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.info(f"**📐 Agent Quant & Technique**\n\n{resultat['quant']}")
        with c2:
            st.info(f"**🌍 Agent Macro & Sentiment**\n\n{resultat['macro']}")
        with c3:
            st.warning(f"**🛡️ Agent Risk Manager**\n\n{resultat['risk']}")

# ------------------------------------------
# ONGLET 2 : ANALYSE TECHNIQUE & ICHIMOKU
# ------------------------------------------
with tab2:
    if df_asset is None:
        st.error(f"Impossible de récupérer les données pour `{custom_ticker}`.")
    else:
        last = df_asset.iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cours Clôture", f"{last['Close']:.2f}")
        m2.metric("RSI (14)", f"{last['RSI']:.1f}")
        m3.metric("ADX (Force Tendance)", f"{last['ADX']:.1f}")
        m4.metric("Score Global", f"{score_global}/100")

        st.line_chart(df_asset[["Close", "MM50", "MM200", "Senkou_A", "Senkou_B"]].tail(250))

# ------------------------------------------
# ONGLET 3 : QUANTITATIF & RISQUE
# ------------------------------------------
with tab3:
    if df_asset is not None:
        last = df_asset.iloc[-1]
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Z-Score (50j)", f"{last['Z_Score']:.2f}")
        q2.metric("Volatilité Réalisée", f"{last['Vol_Realisee']:.1f} %")
        q3.metric("Drawdown Max", f"{last['Drawdown']:.1f} %")
        q4.metric("Ratio de Sharpe (1Y)", f"{last['Sharpe_1Y']:.2f}")

        st.area_chart(df_asset["Drawdown"].tail(250))

# ------------------------------------------
# ONGLET 4 : MACRO, VALO & SENTIMENT
# ------------------------------------------
with tab4:
    st.metric("Score Composite Multi-Piliers", f"{score_global} / 100")
    st.json(sentiment_state)

# ------------------------------------------
# ONGLET 5 : FLUX ACTUALITÉS
# ------------------------------------------
with tab5:
    st.subheader("📰 Flux RSS Macro & Géopolitique en temps réel")
    if not news_items:
        st.info("Aucune actualité chargée pour le moment.")
    else:
        for item in news_items:
            st.markdown(f"- {item}")
