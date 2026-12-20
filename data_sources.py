import logging
import time
from datetime import datetime, timedelta
from io import StringIO
from typing import Any, Dict, Optional

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

# ─────────────────────────────────────────────────────────────
# Configurações de cache e retry
# ─────────────────────────────────────────────────────────────
CACHE_TTL_SUCESSO = 3600  # 1 hora para dados válidos
CACHE_TTL_FALHA = 300     # 5 minutos para falhas (evita travar por 1h)
MAX_RETRIES = 3
RETRY_DELAY = 2           # segundos

logger = logging.getLogger("data_sources")

# Mapeamento de período (string yfinance) → dias aproximados
PERIODO_PARA_DIAS: Dict[str, int] = {
    "1d": 1, "5d": 5, "1mo": 30, "2mo": 60, "3mo": 90,
    "6mo": 180, "1y": 365, "2y": 730, "5y": 1825,
    "10y": 3650, "max": 7300,
}

CHAVES_INFO_PADRAO: Dict[str, Any] = {
    "marketCap": 0, "trailingEps": 0, "bookValue": 0,
    "pegRatio": 0, "enterpriseToEbitda": 0, "returnOnEquity": 0,
    "payoutRatio": 0, "dividendRate": 0, "beta": 0,
    "freeCashflow": 0, "sharesOutstanding": 0, "totalCash": 0,
    "totalDebt": 0, "ebitda": 0, "netDebtToEbitda": 0,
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


def _cache_com_ttl_dinamico(ttl_sucesso: int, ttl_falha: int):
    """
    Decorador que aplica TTL diferente para sucesso e falha.
    Evita que um None temporário fique preso por 1 hora no cache.
    """
    def decorator(func):
        @st.cache_data(ttl=ttl_sucesso, show_spinner=False)
        def wrapper(*args, **kwargs):
            resultado = func(*args, **kwargs)
            return resultado
        return wrapper
    return decorator


# ─────────────────────────────────────────────────────────────
# Fontes de dados
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=CACHE_TTL_FALHA, show_spinner=False)
def buscar_dados_yfinance(
    ticker: str, periodo: str = "1y", intervalo: str = "1d"
) -> Optional[pd.DataFrame]:
    """
    Busca dados do Yahoo Finance com cache curto (5min) para evitar
    travar None por 1h em caso de rate limit temporário.
    """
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


@st.cache_data(ttl=CACHE_TTL_FALHA, show_spinner=False)
def buscar_dados_stooq(ticker: str, periodo: str = "1y") -> Optional[pd.DataFrame]:
    """
    Fallback sem chave: Stooq (suporta .SA e tickers dos EUA, apenas diário).
    Valida resposta HTTP antes de parsear CSV para evitar erros com HTML de erro.
    """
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

        # Valida resposta HTTP antes de parsear
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()

        texto = resp.text.strip()
        if not texto or texto.lower().startswith(("<!doctype", "<html", "no data")):
            logger.info(f"Stooq: resposta inválida/vazia para {tk}")
            return None

        df = pd.read_csv(StringIO(texto), parse_dates=["Date"])

        if df.empty or "Close" not in df.columns:
            logger.info(f"Stooq: sem dados para {tk}")
            return None

        df = df.set_index("Date").rename(columns=str.title)
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        return _normalizar_hist(df[cols])

    except requests.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        logger.error(f"Stooq: HTTP {status} para {tk}")
        return None
    except requests.Timeout:
        logger.error(f"Stooq: timeout para {tk}")
        return None
    except Exception as e:
        logger.error(f"Stooq: erro para {tk}. Erro: {e}")
        return None


@st.cache_data(ttl=CACHE_TTL_SUCESSO, show_spinner=False)
def buscar_info_ativo(ticker: str) -> Dict[str, Any]:
    """
    Busca informações fundamentais do ativo com cache longo (1h).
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
    - Para intervalo == '1d': yfinance → Stooq
    - Para intraday (ex.: '1h'): vai direto para yfinance
    
    Nota: Polygon e ThetaData removidos (requerem chaves pagas).
    """
    tk = (ticker or "").upper().strip()
    if not tk:
        return None

    if intervalo != "1d":
        return buscar_dados_yfinance(tk, periodo=periodo, intervalo=intervalo)

    # 1. Tenta yfinance primeiro
    df = buscar_dados_yfinance(tk, periodo=periodo, intervalo=intervalo)
    if df is not None and not df.empty:
        return df

    # 2. Último recurso: Stooq (somente diário)
    return buscar_dados_stooq(tk, periodo=periodo)
    
