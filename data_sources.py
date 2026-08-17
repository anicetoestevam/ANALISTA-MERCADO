import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
from typing import Optional, Dict
import time
import requests

# Configurações de cache
CACHE_TTL = 3600  # 1 hora
MAX_RETRIES = 3
RETRY_DELAY = 2  # segundos


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def buscar_dados_yfinance(ticker: str, periodo: str = "1y", intervalo: str = "1d") -> Optional[pd.DataFrame]:
    """
    Busca dados do Yahoo Finance com cache e retry.
    """
    for tentativa in range(MAX_RETRIES):
        try:
            ativo = yf.Ticker(ticker)
            hist = ativo.history(period=periodo, interval=intervalo)
            
            if hist.empty:
                return None
                
            return hist
            
        except Exception as e:
            if "Rate Limit" in str(e) or tentativa == MAX_RETRIES - 1:
                st.error(f"Erro ao buscar dados de {ticker} após {MAX_RETRIES} tentativas: {e}")
                return None
            time.sleep(RETRY_DELAY * (2 ** tentativa))  # Exponential backoff


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def buscar_dados_polygon(ticker: str, api_key: str, periodo_dias: int = 365) -> Optional[pd.DataFrame]:
    """
    Busca dados da API Polygon.io (mais estável que yfinance).
    """
    try:
        # Ajusta ticker para formato Polygon
        ticker_poly = ticker.replace(".SA", "")
        
        # Calcula datas
        fim = datetime.now()
        inicio = fim - timedelta(days=periodo_dias)
        
        url = f"https://api.polygon.io/v2/aggs/ticker/{ticker_poly}/range/1/day/{inicio.strftime('%Y-%m-%d')}/{fim.strftime('%Y-%m-%d')}"
        params = {
            "adjusted": "true",
            "sort": "asc",
            "limit": 50000,
            "apiKey": api_key
        }
        
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        
        if data.get("status") != "OK" or not data.get("results"):
            return None
        
        df = pd.DataFrame(data["results"])
        df["Date"] = pd.to_datetime(df["t"], unit="ms")
        df = df.set_index("Date")
        df = df.rename(columns={
            "o": "Open",
            "h": "High",
            "l": "Low",
            "c": "Close",
            "v": "Volume"
        })
        
        return df[["Open", "High", "Low", "Close", "Volume"]]
        
    except Exception as e:
        st.error(f"Erro Polygon: {e}")
        return None


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def buscar_dados_thetadata(ticker: str, user: str, password: str, periodo_dias: int = 365) -> Optional[pd.DataFrame]:
    """
    Busca dados da ThetaData (API profissional).
    """
    try:
        # ThetaData usa autenticação básica
        from requests.auth import HTTPBasicAuth
        
        fim = datetime.now()
        inicio = fim - timedelta(days=periodo_dias)
        
        # Endpoint de dados históricos
        url = f"https://api.thetadata.net/history/{ticker}"
        params = {
            "start": inicio.strftime("%Y-%m-%d"),
            "end": fim.strftime("%Y-%m-%d"),
            "interval": "1d"
        }
        
        response = requests.get(
            url, 
            params=params, 
            auth=HTTPBasicAuth(user, password),
            timeout=10
        )
        
        if response.status_code != 200:
            return None
        
        data = response.json()
        df = pd.DataFrame(data)
        
        if df.empty:
            return None
        
        df["Date"] = pd.to_datetime(df["date"])
        df = df.set_index("Date")
        
        return df[["open", "high", "low", "close", "volume"]].rename(columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume"
        })
        
    except Exception as e:
        st.error(f"Erro ThetaData: {e}")
        return None


def buscar_dados_inteligente(ticker: str, periodo: str = "1y", intervalo: str = "1d") -> Optional[pd.DataFrame]:
    """
    Busca dados usando a melhor fonte disponível com fallback.
    Prioridade: Polygon > ThetaData > yfinance
    """
    # Tenta carregar secrets
    try:
        secrets = st.secrets
    except:
        secrets = {}
    
    # Tenta Polygon primeiro (se tiver chave)
    polygon_key = secrets.get("polygon", {}).get("api_key")
    if polygon_key:
        st.info(f"🔍 Buscando {ticker} via Polygon...")
        df = buscar_dados_polygon(ticker, polygon_key)
        if df is not None:
            return df
    
    # Tenta ThetaData (se tiver credenciais)
    thetadata_config = secrets.get("thetadata", {})
    if thetadata_config.get("user") and thetadata_config.get("pass"):
        st.info(f"🔍 Buscando {ticker} via ThetaData...")
        df = buscar_dados_thetadata(
            ticker, 
            thetadata_config["user"], 
            thetadata_config["pass"]
        )
        if df is not None:
            return df
    
    # Fallback para yfinance
    st.info(f"🔍 Buscando {ticker} via Yahoo Finance...")
    return buscar_dados_yfinance(ticker, periodo, intervalo)


def buscar_info_ativo(ticker: str) -> Dict:
    """
    Busca informações fundamentais do ativo com cache.
    """
    @st.cache_data(ttl=CACHE_TTL, show_spinner=False)
    def _buscar(ticker_interno: str):
        try:
            ativo = yf.Ticker(ticker_interno)
            info = ativo.info
            
            return {
                "marketCap": info.get("marketCap", 0),
                "trailingEps": info.get("trailingEps", 0),
                "bookValue": info.get("bookValue", 0),
                "returnOnEquity": info.get("returnOnEquity", 0),
                "dividendRate": info.get("dividendRate", 0),
                "payoutRatio": info.get("payoutRatio", 0),
                "beta": info.get("beta", 0),
                "enterpriseToEbitda": info.get("enterpriseToEbitda", 0),
                "freeCashflow": info.get("freeCashflow", 0),
                "sharesOutstanding": info.get("sharesOutstanding", 0)
            }
        except:
            return {}
    
    return _buscar(ticker)
