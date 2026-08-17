import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from typing import Optional, Dict, Any

# Importações da sua biblioteca BSM local
from bsm.types import Contract, Market, OptionKind
from bsm.pricing import price as bsm_precificar, d1_d2
from bsm.greeks import greeks as bsm_gregas
from bsm.implied import implied_volatility, ImpliedVolatilityError
from bsm.merton import JumpParameters, jump_price, volatility_smile
from bsm.bounds import price_bounds


class BuscadorDadosOpcoes:
    """Classe responsável por buscar e limpar dados de opções do Yahoo Finance."""
    
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.ativo = yf.Ticker(ticker)

    def obter_vencimentos(self) -> list:
        try:
            return list(self.ativo.options)
        except Exception:
            return []

    def obter_cadeia_opcoes(self, vencimento: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        try:
            cadeia = self.ativo.option_chain(vencimento)
            return cadeia.calls.copy(), cadeia.puts.copy()
        except Exception:
            return pd.DataFrame(), pd.DataFrame()

    def obter_preco_atual(self) -> float:
        try:
            historico = self.ativo.history(period="5d", interval="1d")
            return float(historico["Close"].iloc[-1]) if not historico.empty else 0.0
        except Exception:
            return 0.0


class CalculadoraOpcoes:
    """
    Classe que encapsula os cálculos financeiros utilizando a biblioteca BSM.
    Demonstra o uso de Value Objects (Contract, Market) para validação de fronteira.
    """

    @staticmethod
    def calcular_preco_e_gregas(
        tipo_opcao: str,
        preco_atual: float,
        preco_exercicio: float,
        tempo_anos: float,
        taxa_livre: float,
        volatilidade: float,
        dividendo_yield: float = 0.0
    ) -> Dict[str, Any]:
        """Calcula o preço teórico e as gregas de uma opção europeia."""
        tipo = OptionKind.CALL if tipo_opcao.lower() == "call" else OptionKind.PUT
        
        # Composição: Criando objetos de domínio validados
        contrato = Contract(strike=preco_exercicio, maturity=tempo_anos, kind=tipo)
        mercado = Market(
            spot=preco_atual,
            rate=taxa_livre,
            volatility=volatilidade,
            dividend_yield=dividendo_yield
        )
        
        preco_teorico = bsm_precificar(contrato, mercado)
        d_um, d_dois = d1_d2(preco_atual, preco_exercicio, taxa_livre, dividendo_yield, tempo_anos, volatilidade)
        gregas = bsm_gregas(contrato, mercado)
        limite_inf, limite_sup = price_bounds(tipo, preco_atual, preco_exercicio, taxa_livre, dividendo_yield, tempo_anos)

        return {
            "preco_teorico": preco_teorico,
            "d1": d_um,
            "d2": d_dois,
            "delta": gregas.delta,
            "gamma": gregas.gamma,
            "vega": gregas.vega / 100.0,       # Ajustado para ponto percentual
            "theta_diario": gregas.theta / 365.0, # Ajustado para dia
            "rho": gregas.rho / 10_000.0,      # Ajustado para basis point
            "limite_inferior": limite_inf,
            "limite_superior": limite_sup
        }

    @staticmethod
    def calcular_volatilidade_implicita(
        preco_mercado: float,
        tipo_opcao: str,
        preco_atual: float,
        preco_exercicio: float,
        tempo_anos: float,
        taxa_livre: float,
        dividendo_yield: float = 0.0
    ) -> Dict[str, Any]:
        """Inverte a fórmula de Black-Scholes para encontrar a volatilidade implícita."""
        tipo = OptionKind.CALL if tipo_opcao.lower() == "call" else OptionKind.PUT
        
        try:
            vol_implicita = implied_volatility(
                preco_mercado, tipo, preco_atual, preco_exercicio,
                taxa_livre, dividendo_yield, tempo_anos
            )
            return {"sucesso": True, "volatilidade": vol_implicita, "erro": None}
        except ImpliedVolatilityError as erro:
            return {"sucesso": False, "volatilidade": None, "erro": str(erro)}


class ModeloMerton:
    """Encapsula o modelo de Difusão com Saltos (Jump-Diffusion) de Merton."""
    
    @staticmethod
    def precificar_com_saltos(
        tipo_opcao: str,
        preco_atual: float,
        preco_exercicio: float,
        tempo_anos: float,
        taxa_livre: float,
        vol_difusao: float,
        intensidade_saltos: float,
        media_log_salto: float,
        vol_log_salto: float,
        dividendo_yield: float = 0.0
    ) -> Dict[str, Any]:
        tipo = OptionKind.CALL if tipo_opcao.lower() == "call" else OptionKind.PUT
        
        parametros_salto = JumpParameters(
            intensity=intensidade_saltos,
            mean=media_log_salto,
            volatility=vol_log_salto
        )
        
        preco = jump_price(
            tipo, preco_atual, preco_exercicio, taxa_livre, dividendo_yield,
            tempo_anos, vol_difusao, parametros_salto
        )
        
        return {
            "preco_merton": preco,
            "tamanho_medio_salto_pct": parametros_salto.expected_relative_size * 100
        }

    @staticmethod
    def gerar_sorriso_volatilidade(
        strikes: np.ndarray,
        preco_atual: float,
        tempo_anos: float,
        taxa_livre: float,
        vol_difusao: float,
        intensidade: float,
        media_log: float,
        vol_log: float,
        dividendo_yield: float = 0.0
    ) -> np.ndarray:
        parametros_salto = JumpParameters(intensidade, media_log, vol_log)
        return volatility_smile(
            strikes, spot=preco_atual, rate=taxa_livre, dividend_yield=dividendo_yield,
            maturity=tempo_anos, volatility=vol_difusao, jumps=parametros_salto
        )
