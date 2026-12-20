import logging
import time
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

# ─────────────────────────────────────────────────────────────
# Configurações de cache e retry
# ─────────────────────────────────────────────────────────────
CACHE_TTL = 3600  # 1 hora
MAX_RETRIES = 3
RETRY_DELAY = 2  # segundos

logger = logging.getLogger("data_sources")

# Mapeamento de período (string yfinance) → dias aproximados
PERIODO_PARA_DIAS: Dict[str, int] = {
    "1d": 1, "5d": 5, "1mo": 30, "2mo": 60, "3mo": 90,
    "6mo": 180, "1y": 365, "2y": 730, "5y": 1825,
    "10y": 3650, "max": 7300,
}

CHAVES_INFO_PADRAO: Dict[str, Any] = {
    "marketCap": 0,
    "trailingEps": 0,
    "bookValue": 0,
    "pegRatio": 0,
    "enterpriseToEbitda": 0,
    "returnOnEquity": 0,
    "payoutRatio": 0,
    "dividendRate": 0,
    "beta": 0,
    "freeCashflow": 0,
    "sharesOutstanding": 0,
    "totalCash": 0,
    "totalDebt": 0,
    "ebitda": 0,
    "netDebtToEbitda": 0,
}

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _converter_periodo_para_dias(periodo: str) -> int:
    """Converte '1y', '6mo', 'max' etc. em número de dias."""
    return PERIODO_PARA_DIAS.get(periodo, 365)


def _to_plain_dict(obj: Any) -> Any:
    """Converte recursivamente AttrDict/Mapping do Streamlit em dict puro."""
    if isinstance(obj, dict):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    if hasattr(obj, "items"):
        try:
            return {k: _to_plain_dict(v) for k, v in obj.items()}
        except Exception:
            return obj
    return obj


def _secrets_seguro() -> Dict[str, Any]:
    """Retorna st.secrets como dict puro em todos os níveis."""
    try:
        raw = st.secrets
        if not raw:
            return {}
        convertido = _to_plain_dict(raw)
        return convertido if isinstance(convertido, dict) else {}
    except Exception as e:
        logger.debug(f"st.secrets indisponível: {e}")
        return {}


def _normalizar_hist(hist: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    Normaliza o DataFrame de preços (yfinance, Polygon, ThetaData ou Stooq):
    - Remove MultiIndex de colunas
    - Padroniza nomes essenciais (Open, High, Low, Close, Volume)
    - Remove linhas sem Close
    - Normaliza timezone do índice para UTC naive
    """
    if hist is None or hist.empty:
        return None

    df = hist.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    col_map = {str(c).lower(): c for c in df.columns}
    renames = {}
    for essencial in ("open", "high", "low", "close", "volume"):
        if essencial in col_map:
            atual = col_map[essencial]
            alvo = essencial.capitalize()
            if atual != alvo:
                renames[atual] = alvo
    if renames:
        df = df.rename(columns=renames)

    if "Close" not in df.columns:
        logger.warning("DataFrame sem coluna 'Close' após normalização.")
        return None

    df = df.dropna(subset=["Close"])

    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    df = df.sort_index()
    return df if not df.empty else None


def _fast_info_valor(fast: Any, *chaves: str, padrao: Any = 0) -> Any:
    """Lê chaves de fast_info (compatível com dict ou objeto de atributos)."""
    if not fast:
        return padrao
    for chave in chaves:
        if isinstance(fast, dict) and chave in fast and fast[chave] is not None:
            return fast[chave]
        try:
            val = getattr(fast, chave)
            if val is not None:
                return val
        except Exception:
            continue
    return padrao


# ─────────────────────────────────────────────────────────────
# Fontes de dados
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def buscar_dados_yfinance(
    ticker: str, periodo: str = "1y", intervalo: str = "1d"
) -> Optional[pd.DataFrame]:
    """Busca dados do Yahoo Finance com cache, retry e normalização."""
    tk = (ticker or "").upper().strip()
    if not tk:
        return None

    for tentativa in range(MAX_RETRIES):
        try:
            ativo = yf.Ticker(tk)
            hist = ativo.history(period=periodo, interval=intervalo)

            if hist is None or hist.empty:
                logger.info(f"yfinance: sem dados para {tk} (periodo={periodo}, intervalo={intervalo})")
                return None

            return _normalizar_hist(hist)

        except Exception as e:
            erro_str = str(e).lower()
            eh_transitorio = any(
                token in erro_str
                for token in [
                    "rate limit", "429", "too many requests",
                    "timeout", "connection", "temporary",
                    "http error 5", "http error 4",
                ]
            )
            if eh_transitorio and tentativa < MAX_RETRIES - 1:
                espera = RETRY_DELAY * (2 ** tentativa)
                logger.warning(
                    f"yfinance: erro transitório em {tk} (tentativa {tentativa+1}/{MAX_RETRIES}). "
                    f"Aguardando {espera}s. Erro: {e}"
                )
                time.sleep(espera)
            else:
                logger.error(f"yfinance: falha definitiva em {tk}. Erro: {e}")
                return None
    return None


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def buscar_dados_polygon(
    ticker: str, api_key: str, periodo_dias: int = 365
) -> Optional[pd.DataFrame]:
    """Busca dados diários da API Polygon.io (apenas ativos não-.SA)."""
    tk = (ticker or "").upper().strip()
    if not tk or tk.endswith(".SA") or not api_key:
        return None

    try:
        fim = datetime.now()
        inicio = fim - timedelta(days=max(1, int(periodo_dias)))

        url = (
            f"https://api.polygon.io/v2/aggs/ticker/{tk}"
            f"/range/1/day/{inicio.strftime('%Y-%m-%d')}/{fim.strftime('%Y-%m-%d')}"
        )
        params = {
            "adjusted": "true",
            "sort": "asc",
            "limit": 50000,
            "apiKey": api_key,
        }

        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()

        data = response.json()
        if data.get("status") != "OK" or not data.get("results"):
            logger.info(f"Polygon: sem resultados para {tk} (status={data.get('status')})")
            return None

        df = pd.DataFrame(data["results"])
        df["Date"] = pd.to_datetime(df["t"], unit="ms")
        df = df.set_index("Date").rename(
            columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
        )
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        return _normalizar_hist(df[cols])

    except requests.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        logger.error(f"Polygon: HTTP {status} para {tk}")
        return None
    except requests.Timeout:
        logger.error(f"Polygon: timeout para {tk}")
        return None
    except (ValueError, KeyError) as e:
        logger.error(f"Polygon: JSON inválido para {tk}. Erro: {e}")
        return None
    except Exception as e:
        logger.error(f"Polygon: erro inesperado para {tk}. Erro: {e}")
        return None


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def buscar_dados_thetadata(
    ticker: str, user: str, password: str, periodo_dias: int = 365
) -> Optional[pd.DataFrame]:
    """Busca dados diários da ThetaData."""
    tk = (ticker or "").upper().strip()
    if not tk or not user or not password:
        return None

    try:
        from requests.auth import HTTPBasicAuth

        fim = datetime.now()
        inicio = fim - timedelta(days=max(1, int(periodo_dias)))
        url = f"https://api.thetadata.net/history/{tk}"
        params = {
            "start": inicio.strftime("%Y-%m-%d"),
            "end": fim.strftime("%Y-%m-%d"),
            "interval": "1d",
        }

        response = requests.get(
            url,
            params=params,
            auth=HTTPBasicAuth(user, password),
            timeout=10,
        )
        response.raise_for_status()

        data = response.json()
        df = pd.DataFrame(data)
        if df.empty or "date" not in df.columns:
            logger.info(f"ThetaData: sem dados para {tk}")
            return None

        df["Date"] = pd.to_datetime(df["date"])
        df = df.set_index("Date").rename(
            columns={
                "open": "Open", "high": "High", "low": "Low",
                "close": "Close", "volume": "Volume",
            }
        )
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        return _normalizar_hist(df[cols])

    except requests.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        logger.error(f"ThetaData: HTTP {status} para {tk}")
        return None
    except requests.Timeout:
        logger.error(f"ThetaData: timeout para {tk}")
        return None
    except Exception as e:
        logger.error(f"ThetaData: erro inesperado para {tk}. Erro: {e}")
        return None


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def buscar_dados_stooq(ticker: str, periodo: str = "1y") -> Optional[pd.DataFrame]:
    """Fallback sem chave: Stooq (suporta .SA e tickers dos EUA, apenas diário)."""
    tk = (ticker or "").upper().strip()
    if not tk:
        return None

    try:
        dias = _converter_periodo_para_dias(periodo)
        fim = datetime.now()
        inicio = fim - timedelta(days=dias)
        symbol = tk.lower()  # stooq usa minúsculas: taee11.sa, aapl
        url = (
            f"https://stooq.com/q/d/l/?s={symbol}"
            f"&d1={inicio.strftime('%Y%m%d')}&d2={fim.strftime('%Y%m%d')}&i=d"
        )
        df = pd.read_csv(url, parse_dates=["Date"])
        if df.empty or "Close" not in df.columns:
            logger.info(f"Stooq: sem dados para {tk}")
            return None
        df = df.set_index("Date").rename(columns=str.title)
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        return _normalizar_hist(df[cols])
    except Exception as e:
        logger.error(f"Stooq: erro para {tk}. Erro: {e}")
        return None


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def buscar_info_ativo(ticker: str) -> Dict[str, Any]:
    """
    Busca informações fundamentais do ativo com cache.
    Se `info` vier vazio ou falhar (ex.: rate limit), faz fallback para `fast_info`
    preservando todas as chaves esperadas pelo app.py.
    """
    tk = (ticker or "").upper().strip()
    if not tk:
        return {}

    try:
        ativo = yf.Ticker(tk)
        info = ativo.info or {}

        if not info:
            fast = getattr(ativo, "fast_info", None)
            resultado = dict(CHAVES_INFO_PADRAO)
            resultado["marketCap"] = _fast_info_valor(fast, "market_cap", "marketCap", padrao=0)
            resultado["sharesOutstanding"] = _fast_info_valor(fast, "shares", "sharesOutstanding", padrao=0)
            logger.warning(f"buscar_info_ativo: info vazio para {tk}, usando fallback fast_info.")
            return resultado

        return {
            chave: info.get(chave, valor_padrao)
            for chave, valor_padrao in CHAVES_INFO_PADRAO.items()
        }

    except Exception as e:
        logger.error(f"buscar_info_ativo: erro ao buscar {tk}. Erro: {e}")
        try:
            fast = getattr(yf.Ticker(tk), "fast_info", None)
            if fast:
                resultado = dict(CHAVES_INFO_PADRAO)
                resultado["marketCap"] = _fast_info_valor(fast, "market_cap", "marketCap", padrao=0)
                resultado["sharesOutstanding"] = _fast_info_valor(fast, "shares", "sharesOutstanding", padrao=0)
                return resultado
        except Exception:
            pass
        return {}


# ─────────────────────────────────────────────────────────────
# Roteador inteligente
# ─────────────────────────────────────────────────────────────

def buscar_dados_inteligente(
    ticker: str, periodo: str = "1y", intervalo: str = "1d"
) -> Optional[pd.DataFrame]:
    """
    Busca dados usando a melhor fonte disponível com fallback.
    - Para intervalo == '1d': Polygon (não-.SA) > ThetaData > yfinance > Stooq
    - Para intraday (ex.: '1h'): vai direto para yfinance
    """
    tk = (ticker or "").upper().strip()
    if not tk:
        return None

    if intervalo != "1d":
        return buscar_dados_yfinance(tk, periodo=periodo, intervalo=intervalo)

    dias = _converter_periodo_para_dias(periodo)
    secrets = _secrets_seguro()

    # 1. Polygon (apenas tickers fora da B3 / sem sufixo .SA)
    polygon_cfg = secrets.get("polygon")
    polygon_key = polygon_cfg.get("api_key") if isinstance(polygon_cfg, dict) else None
    if polygon_key and not tk.endswith(".SA"):
        try:
            df = buscar_dados_polygon(tk, polygon_key, periodo_dias=dias)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            logger.warning(f"Polygon falhou para {tk}, tentando próxima fonte. Erro: {e}")

    # 2. ThetaData
    thetadata_cfg = secrets.get("thetadata")
    if isinstance(thetadata_cfg, dict):
        td_user = thetadata_cfg.get("user")
        td_pass = thetadata_cfg.get("pass")
        if td_user and td_pass:
            try:
                df = buscar_dados_thetadata(tk, td_user, td_pass, periodo_dias=dias)
                if df is not None and not df.empty:
                    return df
            except Exception as e:
                logger.warning(f"ThetaData falhou para {tk}, tentando yfinance. Erro: {e}")

    # 3. Fallback para yfinance
    df = buscar_dados_yfinance(tk, periodo=periodo, intervalo=intervalo)
    if df is not None and not df.empty:
        return df

    # 4. Último recurso: Stooq (somente diário)
    return buscar_dados_stooq(tk, periodo=periodo)
