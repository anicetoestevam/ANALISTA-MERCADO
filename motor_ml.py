import numpy as np
import pandas as pd
import yfinance as yf
import joblib
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Configuração de diretório de cache para os modelos treinados
DIRETORIO_CACHE = Path.home() / ".cache_analisador_ml"
DIRETORIO_CACHE.mkdir(parents=True, exist_ok=True)


class PreparadorDeDados:
    """Classe responsável pela engenharia de atributos (feature engineering)."""
    
    @staticmethod
    def calcular_atributos(df: pd.DataFrame) -> pd.DataFrame:
        atributos = pd.DataFrame(index=df.index)
        
        # Retornos
        atributos["retorno_1"] = df["Close"].pct_change()
        atributos["retorno_5"] = df["Close"].pct_change(5)
        
        # Volatilidade (desvio padrão dos retornos)
        atributos["volatilidade_20"] = atributos["retorno_1"].rolling(20).std()
        atributos["volatilidade_60"] = atributos["retorno_1"].rolling(60).std()
        
        # Distância em relação às Médias Móveis (SMA)
        for periodo in [20, 50, 200]:
            media = df["Close"].rolling(periodo).mean()
            atributos[f"distancia_sma_{periodo}"] = (df["Close"] - media) / media
            
        # Indicador RSI (Relative Strength Index)
        delta = df["Close"].diff()
        ganho = delta.where(delta > 0, 0.0).rolling(14).mean()
        perda = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = ganho / perda.replace(0, 1e-9)
        atributos["rsi"] = 100 - (100 / (1 + rs))
        
        # Bandas de Bollinger
        sma_20 = df["Close"].rolling(20).mean()
        std_20 = df["Close"].rolling(20).std()
        atributos["bb_posicao"] = (df["Close"] - (sma_20 - 2 * std_20)) / (4 * std_20)
        
        # Volume relativo
        atributos["volume_relativo"] = df["Volume"] / df["Volume"].rolling(20).mean()
        
        return atributos.dropna()

    @staticmethod
    def criar_rotulo_direcao(df: pd.DataFrame, horizonte: int = 5) -> pd.Series:
        """Cria rótulo binário: 1 se o preço subir no horizonte, 0 caso contrário."""
        retorno_futuro = df["Close"].pct_change(horizonte).shift(-horizonte)
        return (retorno_futuro > 0.001).astype(int) # 0.1% de margem de segurança


class ClassificadorDeMercado:
    """Encapsula o ciclo de vida do modelo de Machine Learning (treino, salvamento, predição)."""
    
    def __init__(self, ticker: str, horizonte_dias: int = 5):
        self.ticker = ticker.upper()
        self.horizonte_dias = horizonte_dias
        self.caminho_modelo = DIRETORIO_CACHE / f"{self.ticker}_modelo.joblib"
        self.caminho_scaler = DIRETORIO_CACHE / f"{self.ticker}_scaler.joblib"
        
        self.modelo = None
        self.scaler = None
        self.nomes_atributos = None
        self.metricas_treino = {}

    def buscar_dados(self, periodo: str = "2y", intervalo: str = "1d") -> pd.DataFrame:
        try:
            # Tenta com sufixo .SA se for brasileiro e não tiver sufixo
            ticker_busca = self.ticker if "." in self.ticker or "=" in self.ticker else f"{self.ticker}.SA"
            dados = yf.Ticker(ticker_busca).history(period=periodo, interval=intervalo)
            if dados.empty and "." in self.ticker:
                dados = yf.Ticker(self.ticker.replace(".SA", "")).history(period=periodo, interval=intervalo)
            return dados
        except Exception:
            return pd.DataFrame()

    def treinar(self, forcar_retreino: bool = False) -> tuple[bool, str]:
        """Treina o modelo e o salva em disco."""
        if self.caminho_modelo.exists() and not forcar_retreino:
            self.carregar()
            return True, "Modelo carregado do cache."

        dados = self.buscar_dados()
        if dados.empty or len(dados) < 250:
            return False, "Dados históricos insuficientes para treinamento."

        # Engenharia de atributos e rótulos
        x_bruto = PreparadorDeDados.calcular_atributos(dados)
        y = PreparadorDeDados.criar_rotulo_direcao(dados, self.horizonte_dias)
        
        # Alinhamento dos índices após dropna
        dados_comuns = x_bruto.index.intersection(y.index)
        x = x_bruto.loc[dados_comuns]
        y = y.loc[dados_comuns]
        
        if len(x) < 200:
            return False, "Amostras válidas insuficientes após limpeza."

        self.nomes_atributos = list(x.columns)
        
        # Divisão Treino/Teste (80/20)
        limite_treino = int(len(x) * 0.8)
        x_treino, x_teste = x.iloc[:limite_treino], x.iloc[limite_treino:]
        y_treino, y_teste = y.iloc[:limite_treino], y.iloc[limite_treino:]

        # Padronização (Scaler) e Modelo (Random Forest)
        self.scaler = StandardScaler()
        x_treino_padronizado = self.scaler.fit_transform(x_treino)
        x_teste_padronizado = self.scaler.transform(x_teste)

        self.modelo = RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42, class_weight='balanced'
        )
        self.modelo.fit(x_treino_padronizado, y_treino)

        # Avaliação
        acuracia = accuracy_score(y_teste, self.modelo.predict(x_teste_padronizado))
        self.metricas_treino = {
            "acuracia": float(acuracia),
            "amostras": int(len(x)),
            "data_treino": datetime.now().strftime("%Y-%m-%d %H:%M")
        }

        # Salvamento
        joblib.dump(self.modelo, self.caminho_modelo)
        joblib.dump(self.scaler, self.caminho_scaler)
        joblib.dump(self.metricas_treino, DIRETORIO_CACHE / f"{self.ticker}_metricas.joblib")

        return True, f"Treinado com sucesso! Acurácia: {acuracia:.1%}"

    def carregar(self) -> bool:
        if self.caminho_modelo.exists():
            self.modelo = joblib.load(self.caminho_modelo)
            self.scaler = joblib.load(self.caminho_scaler)
            self.metricas_treino = joblib.load(DIRETORIO_CACHE / f"{self.ticker}_metricas.joblib")
            return True
        return False

    def prever(self) -> dict:
        if not self.modelo:
            if not self.carregar():
                return {"erro": "Modelo não treinado."}
        
        dados_recentes = self.buscar_dados(periodo="6mo")
        if dados_recentes.empty:
            return {"erro": "Falha ao buscar dados recentes."}
            
        atributos_recentes = PreparadorDeDados.calcular_atributos(dados_recentes)
        if len(atributos_recentes) == 0:
            return {"erro": "Dados insuficientes para predição."}
            
        # Pega a última linha (dia atual)
        x_atual = atributos_recentes.iloc[[-1]][self.nomes_atributos]
        x_atual_padronizado = self.scaler.transform(x_atual)
        
        probabilidade_alta = float(self.modelo.predict_proba(x_atual_padronizado)[0][1])
        
        # Lógica de decisão
        if probabilidade_alta > 0.60:
            sinal = "COMPRA 🟢"
        elif probabilidade_alta < 0.40:
            sinal = "VENDA 🔴"
        else:
            sinal = "NEUTRO ⚪"

        return {
            "sinal": sinal,
            "probabilidade_alta": probabilidade_alta,
            "probabilidade_baixa": 1.0 - probabilidade_alta,
            "confianca": abs(probabilidade_alta - 0.5) * 2,
            "metricas": self.metricas_treino
        }

    def detectar_regime(self) -> dict:
        """Analisa a tendência macro para classificar o regime de mercado."""
        dados = self.buscar_dados(periodo="1y")
        if dados.empty or len(dados) < 200:
            return {"regime": "INDEFINIDO", "erro": "Dados insuficientes"}
            
        fechamento = dados["Close"]
        atual = float(fechamento.iloc[-1])
        sma_50 = float(fechamento.rolling(50).mean().iloc[-1])
        sma_200 = float(fechamento.rolling(200).mean().iloc[-1])
        retorno_20d = float(fechamento.pct_change(20).iloc[-1] * 100)
        
        if atual > sma_50 > sma_200 and retorno_20d > 0:
            regime = "ALTA (BULL) 🐂"
        elif atual < sma_50 < sma_200 and retorno_20d < 0:
            regime = "BAIXA (BEAR) 🐻"
        else:
            regime = "LATERAL 🦀"
            
        return {
            "regime": regime,
            "preco_atual": atual,
            "sma_50": sma_50,
            "sma_200": sma_200,
            "retorno_20d": retorno_20d
        }
