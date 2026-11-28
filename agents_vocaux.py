import asyncio
import json
import tempfile
import requests
import edge_tts
from groq import Groq
from google import genai
from google.genai import types


# ==========================================
# 1. MOTEUR LLM HYBRIDE (GROQ -> GEMINI -> OPENROUTER)
# ==========================================
def call_llm_chain(messages, groq_key="", gemini_key="", openrouter_key="", temperature=0.3):
    """Tente Groq, puis Gemini, puis OpenRouter en cascade."""
    # 1. Groq (Rapide & Gratuit)
    if groq_key:
        try:
            client = Groq(api_key=groq_key)
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                temperature=temperature,
                max_tokens=1024,
            )
            return resp.choices[0].message.content, "Groq (Llama 3.3 70B)"
        except Exception:
            pass

    # 2. Gemini (Renfort 1)
    if gemini_key:
        try:
            client = genai.Client(api_key=gemini_key)
            system_instruction = next((m["content"] for m in messages if m["role"] == "system"), "")
            user_prompt = "\n\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in messages if m["role"] != "system"
            )
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                ),
            )
            return resp.text, "Gemini 2.5 Flash"
        except Exception:
            pass

    # 3. OpenRouter (Renfort 2)
    if openrouter_key:
        try:
            resp = requests.post(
                "https://openrouter.ai",
                headers={
                    "Authorization": f"Bearer {openrouter_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "meta-llama/llama-3.3-70b-instruct:free",
                    "messages": messages,
                    "temperature": temperature,
                },
                timeout=25,
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"], "OpenRouter (Free)"
        except Exception:
            pass

    return "❌ Aucune clé API valide n'a répondu. Vérifiez vos clés dans la barre latérale.", "Erreur"


# ==========================================
# 2. OUTILS DE DONNÉES POUR LES AGENTS
# ==========================================
def build_agent_context(ticker, df, sentiment_dict, news_list):
    """Prépare les métriques structurées que les agents vont inspecter."""
    if df is None or df.empty:
        tech_summary = f"Données indisponibles pour {ticker}."
    else:
        last = df.iloc[-1]
        prev = df.iloc[-2]
        var_1d = ((last["Close"] - prev["Close"]) / prev["Close"]) * 100
        tendance_mm = "Haussière (Prix > MM50 > MM200)" if (last["Close"] > last["MM50"] > last["MM200"]) else (
            "Baissière (Prix < MM50 < MM200)" if (last["Close"] < last["MM50"] < last["MM200"]) else "Mixte / Transition"
        )
        nuage = "Au-dessus du nuage Ichimoku" if last["Close"] > max(last["Senkou_A"], last["Senkou_B"]) else (
            "Sous le nuage Ichimoku" if last["Close"] < min(last["Senkou_A"], last["Senkou_B"]) else "Dans le nuage Ichimoku"
        )
        tech_summary = {
            "ticker": ticker,
            "prix_cloture": round(float(last["Close"]), 2),
            "variation_jour_pct": round(float(var_1d), 2),
            "tendance_mm": tendance_mm,
            "ichimoku": nuage,
            "rsi_14": round(float(last["RSI"]), 1),
            "macd_hist": round(float(last["MACD_Hist"]), 3),
            "adx_14": round(float(last["ADX"]), 1),
            "z_score_50j": round(float(last["Z_Score"]), 2),
            "volatilite_annualisee_pct": round(float(last["Vol_Realisee"]), 1),
            "drawdown_max_pct": round(float(last["Drawdown"]), 1),
            "sharpe_1an": round(float(last["Sharpe_1Y"]), 2),
        }

    return json.dumps(
        {
            "donnees_techniques": tech_summary,
            "macro_et_sentiment": sentiment_dict,
            "actualites_recentes": news_list[:8],
        },
        ensure_ascii=False,
        indent=2,
    )
# ==========================================
# 3. COMITÉ MULTI-AGENTS (4 AGENTS SPÉCIALISÉS)
# ==========================================
def run_investment_committee(user_question, ticker, df, sentiment_dict, news_list, keys):
    """Fait débattre 4 agents IA et génère une synthèse écrite + une réponse orale."""
    context_json = build_agent_context(ticker, df, sentiment_dict, news_list)
    groq_k, gem_k, or_k = keys.get("groq"), keys.get("gemini"), keys.get("openrouter")

    # AGENT 1 : Analytique Quantitatif & Technique
    quant_msg = [
        {
            "role": "system",
            "content": (
                "Tu es l'Agent Quantitatif & Technique d'un fonds institutionnel. "
                "Analyse uniquement les chiffres techniques (RSI, Ichimoku, Z-Score, Sharpe, Drawdown, ADX). "
                "Sois factuel, précis et concis (5 lignes max)."
            ),
        },
        {"role": "user", "content": f"Question utilisateur : {user_question}\n\nDonnées marché :\n{context_json}"},
    ]
    avis_quant, src_quant = call_llm_chain(quant_msg, groq_k, gem_k, or_k, temperature=0.2)

    # AGENT 2 : Stratégiste Macro & Sentiment
    macro_msg = [
        {
            "role": "system",
            "content": (
                "Tu es l'Agent Stratégiste Macro & Sentiment. "
                "Évalue le contexte macro (PMI, CAPE Shiller, Buffett Indicator, Put/Call, AAII) "
                "et l'impact des actualités récentes sur l'actif. Sois percutant (5 lignes max)."
            ),
        },
        {"role": "user", "content": f"Question utilisateur : {user_question}\n\nDonnées marché :\n{context_json}"},
    ]
    avis_macro, src_macro = call_llm_chain(macro_msg, groq_k, gem_k, or_k, temperature=0.3)

    # AGENT 3 : Risk Manager (Avocat du Diable)
    risk_msg = [
        {
            "role": "system",
            "content": (
                "Tu es le Chief Risk Officer (Avocat du Diable). "
                "Critique les analyses de tes collègues Quant et Macro. Identifie les pièges, "
                "les excès de valorisation, les risques de volatilité ou faux signaux. (5 lignes max)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question : {user_question}\n\nAvis Quant : {avis_quant}\n\nAvis Macro : {avis_macro}\n\n"
                f"Données brutes :\n{context_json}"
            ),
        },
    ]
    avis_risk, src_risk = call_llm_chain(risk_msg, groq_k, gem_k, or_k, temperature=0.3)

    # AGENT 4 : Gérant de Portefeuille (Décision + Version Orale)
    pm_msg = [
        {
            "role": "system",
            "content": (
                "Tu es le Gérant de Portefeuille Senior qui préside le comité. "
                "Tu dois répondre directement à l'utilisateur en synthétisant les 3 avis précédents. "
                "Structure ta réponse en DEUX parties séparées exactement par la balise '---ORAL---' :\n"
                "1) Avant '---ORAL---' : Synthèse écrite structurée (Verdict, Scénario Haussier, Scénario Baissier, Gestion du risque).\n"
                "2) Après '---ORAL---' : Un résumé parlé naturel, fluide et direct de 3 à 4 phrases maximum "
                "(sans astérisques, sans markdown, sans tableaux, prêt à être lu à haute voix)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question de l'investisseur : {user_question}\n\n"
                f"--- AVIS QUANT ({src_quant}) ---\n{avis_quant}\n\n"
                f"--- AVIS MACRO ({src_macro}) ---\n{avis_macro}\n\n"
                f"--- AVIS RISK MANAGER ({src_risk}) ---\n{avis_risk}"
            ),
        },
    ]
    synthese_brute, src_pm = call_llm_chain(pm_msg, groq_k, gem_k, or_k, temperature=0.35)

    if "---ORAL---" in synthese_brute:
        texte_ecrit, texte_oral = synthese_brute.split("---ORAL---", 1)
    else:
        texte_ecrit = synthese_brute
        texte_oral = synthese_brute[:450]

    return {
        "quant": (avis_quant, src_quant),
        "macro": (avis_macro, src_macro),
        "risk": (avis_risk, src_risk),
        "ecrit": texte_ecrit.strip(),
        "oral": texte_oral.strip().replace("*", "").replace("#", ""),
        "source_pm": src_pm,
    }


# ==========================================
# 4. PIPELINE VOCAL (STT WHISPER + TTS EDGE)
# ==========================================
def speech_to_text(audio_bytes, groq_key="", gemini_key=""):
    """Transcrit la voix de l'utilisateur en texte français."""
    if groq_key:
        try:
            client = Groq(api_key=groq_key)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            with open(tmp_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    file=(tmp_path, audio_file.read()),
                    model="whisper-large-v3-turbo",
                    language="fr",
                )
            return transcription.text
        except Exception:
            pass

    if gemini_key:
        try:
            client = genai.Client(api_key=gemini_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    "Transcris exactement cet audio en français, sans ajouter de commentaire :",
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                ],
            )
            return resp.text.strip()
        except Exception:
            pass

    return None


async def _generate_tts_async(text, voice, output_path):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


def text_to_speech(text, voice="fr-FR-HenriNeural"):
    """Convertit la réponse de l'agent en audio MP3 naturel."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        out_path = tmp.name
    asyncio.run(_generate_tts_async(text, voice, out_path))
    with open(out_path, "rb") as f:
        return f.read()
