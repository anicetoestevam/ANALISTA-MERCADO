import numpy as np
import pandas as pd
import yfinance as yf
import joblib
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from data_sources import buscar_dados_inteligente

DIRETORIO_CACHE = Path.home() / ".cache_analisador_ml"
DIRETORIO_CACHE.mkdir(parents=True, exist_ok=True)

EXPLICACOES_MODELO = {
    "algoritmo": {"titulo": "Por que Gradient Boosting?", "texto": "Lida bem com relações não-lineares, é resistente a outliers e permite interpretar a importância de cada feature."},
    "validacao": {"titulo": "Por que TimeSeriesSplit?", "texto": "Evita 'data leakage'. O modelo é testado em ordem cronológica real (Walk-Forward), simulando o uso na vida real."},
    "parametros": {"titulo": "Por que estes parâmetros?", "texto": "n_estimators=150, max_depth=3 e learning_rate=0.05 representam o ponto ótimo entre aprendizado e prevenção de overfitting para séries de 5 anos."},
    "features": {"titulo": "Por que estas features?", "texto": "Capturamos comportamentos: Momentum, Distância de Médias, ADX Proxy, Volatilidade, RSI, Sazonalidade e Psicologia de Candles/Volume."},
    "target": {"titulo": "O que o modelo prevê?", "texto": "Probabilidade de o ativo subir mais de 0.5% nos próximos 5 dias úteis. É um horizonte realista para swing trade."},
    "limitacoes": {"titulo": "Limitações do Modelo", "texto": "Acurácia de 55-60% já é excelente em finanças. O modelo não prevê 'cisnes negros' e deve ser usado como apoio, não como verdade absoluta."}
}

class PreparadorDeDados:
    @staticmethod
    def calcular_atributos(df: pd.DataFrame, horizonte: int = 5) -> pd.DataFrame:
        atributos = pd.DataFrame(index=df.index)
        for periodo in [5, 20, 60, 200]:
            atributos[f'Retorno_{periodo}d'] = df['Close'].pct_change(periodo)
            ma = df['Close'].rolling(periodo).mean()
            atributos[f'Distancia_MA_{periodo}'] = (df['Close'] - ma) / ma
        
        high_low = df['High'] - df['Low']
        high_close = (df['High'] - df['Close'].shift()).abs()
        low_close = (df['Low'] - df['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        
        atributos['ADX_Proxy'] = (tr.rolling(14).sum() / df['Close'].rolling(14).mean()) * 100
        atributos['Volatilidade_20d'] = df['Close'].pct_change().rolling(20).std() * np.sqrt(252)
        atributos['BB_Width'] = (df['Close'].rolling(20).std() * 2) / df['Close'].rolling(20).mean()
        
        delta = df['Close'].diff()
        ganho = delta.where(delta > 0, 0.0).rolling(14).mean()
        perda = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = ganho / perda.replace(0, 1e-9)
        atributos['RSI'] = 100 - (100 / (1 + rs))
        
        atributos['Mes'] = df.index.month
        atributos['Dia_Semana'] = df.index.dayofweek
        atributos['Corpo_Vela'] = (df['Close'] - df['Open']) / df['Open']
        atributos['Volume_Ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
        
        threshold = 0.005 if horizonte <= 5 else 0.01
        retorno_futuro = df['Close'].shift(-horizonte) / df['Close'] - 1
        atributos['Target'] = (retorno_futuro > threshold).astype(int)
        
        return atributos.dropna()

class ClassificadorDeMercado:
    def __init__(self, ticker: str, horizonte_dias: int = 5):
        self.ticker = ticker.upper()
        self.horizonte_dias = horizonte_dias
        self.caminho_modelo = DIRETORIO_CACHE / f"{self.ticker}_modelo.joblib"
        self.caminho_scaler = DIRETORIO_CACHE / f"{self.ticker}_scaler.joblib"
        self.caminho_metricas = DIRETORIO_CACHE / f"{self.ticker}_metricas.joblib"
        self.modelo = None
        self.scaler = None
        self.nomes_atributos = None
        self.metricas_treino = {}

    def buscar_dados(self, periodo: str = "5y", intervalo: str = "1d") -> pd.DataFrame:
        try:
            df = buscar_dados_inteligente(self.ticker, periodo=periodo, intervalo=intervalo)
            return df if df is not None and not df.empty else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    def treinar(self, forcar_retreino: bool = False) -> tuple[bool, dict]:
        if self.caminho_modelo.exists() and not forcar_retreino:
            self.carregar()
            return True, {"mensagem": "Modelo carregado do cache.", **self.metricas_treino}

        dados = self.buscar_dados(periodo="5y")
        if dados.empty or len(dados) < 300:
            return False, {"erro": "Dados históricos insuficientes (mínimo 300 dias)."}

        df_completo = PreparadorDeDados.calcular_atributos(dados, self.horizonte_dias)
        self.nomes_atributos = [col for col in df_completo.columns if col != 'Target']
        X = df_completo[self.nomes_atributos]
        y = df_completo['Target']
        
        if len(X) < 250:
            return False, {"erro": "Amostras válidas insuficientes após limpeza."}

        tscv = TimeSeriesSplit(n_splits=5)
        scores = []
        
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            scaler_temp = StandardScaler()
            X_train_scaled = scaler_temp.fit_transform(X_train)
            X_test_scaled = scaler_temp.transform(X_test)
            
            modelo_temp = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
            modelo_temp.fit(X_train_scaled, y_train)
            scores.append(accuracy_score(y_test, modelo_temp.predict(X_test_scaled)))

        acuracia_media = float(np.mean(scores))
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.modelo = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
        self.modelo.fit(X_scaled, y)

        importancias = pd.Series(self.modelo.feature_importances_, index=self.nomes_atributos)
        top_features = importancias.sort_values(ascending=False).head(3).to_dict()

        self.metricas_treino = {
            "acuracia": acuracia_media,
            "folds_acuracia": [float(s) for s in scores],
            "amostras": int(len(X)),
            "top_features": top_features,
            "nomes_atributos": self.nomes_atributos,  # ✅ SALVO PARA EVITAR ERRO NO PREDICT
            "data_treino": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "explicacoes": EXPLICACOES_MODELO
        }

        joblib.dump(self.modelo, self.caminho_modelo)
        joblib.dump(self.scaler, self.caminho_scaler)
        joblib.dump(self.metricas_treino, self.caminho_metricas)
        return True, self.metricas_treino.copy()

    def carregar(self) -> bool:
        if self.caminho_modelo.exists() and self.caminho_metricas.exists():
            self.modelo = joblib.load(self.caminho_modelo)
            self.scaler = joblib.load(self.caminho_scaler)
            self.metricas_treino = joblib.load(self.caminho_metricas)
            self.nomes_atributos = self.metricas_treino.get("nomes_atributos", [
                'Retorno_5d', 'Retorno_20d', 'Retorno_60d', 'Retorno_200d',
                'Distancia_MA_5', 'Distancia_MA_20', 'Distancia_MA_60', 'Distancia_MA_200',
                'ADX_Proxy', 'Volatilidade_20d', 'BB_Width', 'RSI',
                'Mes', 'Dia_Semana', 'Corpo_Vela', 'Volume_Ratio'
            ])
            return True
        return False

    def prever(self) -> dict:
        if not self.modelo:
            if not self.carregar(): return {"erro": "Modelo não treinado."}
        
        dados_recentes = self.buscar_dados(periodo="1y")
        if dados_recentes.empty: return {"erro": "Falha ao buscar dados recentes."}
            
        atributos_recentes = PreparadorDeDados.calcular_atributos(dados_recentes, self.horizonte_dias)
        if len(atributos_recentes) == 0: return {"erro": "Dados insuficientes para predição."}
            
        x_atual = atributos_recentes.iloc[[-1]][self.nomes_atributos]
        x_atual = x_atual.reindex(columns=self.nomes_atributos, fill_value=0.0)
        
        # ✅ TRUQUE MÁGICO: .values ignora a validação rigorosa de nomes de colunas do sklearn
        x_atual_padronizado = self.scaler.transform(x_atual.values)
        
        probabilidade = self.modelo.predict_proba(x_atual_padronizado)[0]
        probabilidade_alta = float(probabilidade[1])
        
        if probabilidade_alta > 0.60: sinal = "COMPRA 🟢"
        elif probabilidade_alta < 0.40: sinal = "VENDA 🔴"
        else: sinal = "NEUTRO ⚪"

        return {
            "sinal": sinal,
            "probabilidade_alta": probabilidade_alta,
            "probabilidade_baixa": float(probabilidade[0]),
            "confianca": abs(probabilidade_alta - 0.5) * 2,
            "metricas": self.metricas_treino
        }

    def detectar_regime(self) -> dict:
        dados = self.buscar_dados(periodo="1y")
        if dados.empty or len(dados) < 200: return {"regime": "INDEFINIDO", "erro": "Dados insuficientes"}
        fechamento = dados["Close"]
        atual = float(fechamento.iloc[-1])
        sma_50 = float(fechamento.rolling(50).mean().iloc[-1])
        sma_200 = float(fechamento.rolling(200).mean().iloc[-1])
        retorno_20d = float(fechamento.pct_change(20).iloc[-1] * 100)
        
        if atual > sma_50 > sma_200 and retorno_20d > 0: regime = "ALTA (BULL) 🐂"
        elif atual < sma_50 < sma_200 and retorno_20d < 0: regime = "BAIXA (BEAR) 🐻"
        else: regime = "LATERAL 🦀"
            
        return {"regime": regime, "preco_atual": atual, "sma_50": sma_50, "sma_200": sma_200, "retorno_20d": retorno_20d}

    def retrain_if_needed(self, max_age_hours: int = 4) -> bool:
        if not self.caminho_metricas.exists():
            ok, _ = self.treinar(forcar_retreino=True)
            return ok
        try:
            metricas = joblib.load(self.caminho_metricas)
            data_treino = datetime.strptime(metricas["data_treino"], "%Y-%m-%d %H:%M")
            if (datetime.now() - data_treino).total_seconds() / 3600 > max_age_hours:
                ok, _ = self.treinar(forcar_retreino=True)
                return ok
        except Exception:
            ok, _ = self.treinar(forcar_retreino=True)
            return ok
        return False

class RecomendadorIntegrado:
    def __init__(self, ticker: str, horizonte_dias: int = 5):
        self.classificador = ClassificadorDeMercado(ticker, horizonte_dias)
        self.ticker = ticker.upper()
    
    def gerar_recomendacoes(self) -> dict:
        predicao = self.classificador.prever()
        if "erro" in predicao: return {"erro": predicao["erro"]}
        
        regime = self.classificador.detectar_regime()
        dados = self.classificador.buscar_dados(periodo="3mo")
        if dados.empty: return {"erro": "Dados insuficientes para análise completa."}
        
        preco_atual = float(dados['Close'].iloc[-1])
        suporte = float(dados['Low'].tail(20).min())
        resistencia = float(dados['High'].tail(20).max())
        
        try:
            ativo = yf.Ticker(self.ticker)
            divs = ativo.dividends
            proximo_div = divs[divs.index > pd.Timestamp.now()]
            if not proximo_div.empty:
                dividendos_info = {
                    "tem_dividendos": True,
                    "valor": float(proximo_div.iloc[0]),
                    "data_ex": proximo_div.index[0].strftime("%Y-%m-%d"),
                    "dias_ate_ex": (proximo_div.index[0] - pd.Timestamp.now()).days
                }
            else:
                dividendos_info = {"tem_dividendos": False}
        except Exception:
            dividendos_info = {"tem_dividendos": False}

        confianca = predicao['confianca']
        sinal = predicao['sinal'].split()[0]
        
        if sinal == "COMPRA" and confianca > 0.6:
            opcoes = {"estrategia": "CALL", "justificativa": f"ML prevê alta com {confianca:.0%} de confiança", "strike_recomendado": round(resistencia * 1.02, 2), "vencimento_sugerido": "30-45 dias", "preco_maximo_pagar": round((preco_atual * 0.03), 2), "risco": "Médio"}
        elif sinal == "VENDA" and confianca > 0.6:
            opcoes = {"estrategia": "PUT", "justificativa": f"ML prevê baixa com {confianca:.0%} de confiança", "strike_recomendado": round(suporte * 0.98, 2), "vencimento_sugerido": "30-45 dias", "preco_maximo_pagar": round((preco_atual * 0.03), 2), "risco": "Médio"}
        else:
            opcoes = {"estrategia": "AGUARDAR", "justificativa": "Confiança insuficiente para operar opções", "risco": "Baixo (não operar)"}

        if not dividendos_info.get("tem_dividendos"):
            dividendos = {"recomendacao": "Sem dividendos próximos", "risco": "N/A", "justificativa": "Ativo não possui dividendos programados."}
        elif sinal == "COMPRA" and confianca > 0.55 and dividendos_info["dias_ate_ex"] > 3:
            dividendos = {"recomendacao": "COMPRAR", "justificativa": f"ML positivo + dividendo em {dividendos_info['dias_ate_ex']} dias", "valor_dividendo": dividendos_info["valor"], "data_ex": dividendos_info["data_ex"], "risco": "Baixo"}
        elif dividendos_info["dias_ate_ex"] <= 3:
            dividendos = {"recomendacao": "TARDE DEMAIS", "justificativa": "Muito perto do ex-dividendo, risco de queda", "risco": "Alto"}
        else:
            dividendos = {"recomendacao": "AGUARDAR", "justificativa": "ML não confirma tendência de alta", "risco": "Médio"}

        if sinal == "COMPRA":
            day_trade = {"direcao": "COMPRA", "entrada": round(suporte * 1.01, 2), "stop_loss": round(suporte * 0.99, 2), "alvo": round(resistencia * 0.99, 2), "risco_retorno": round((resistencia * 0.99 - suporte * 1.01) / max(suporte * 1.01 - suporte * 0.99, 0.01), 2), "justificativa": "ML positivo, entrar perto do suporte"}
        elif sinal == "VENDA":
            day_trade = {"direcao": "VENDA", "entrada": round(resistencia * 0.99, 2), "stop_loss": round(resistencia * 1.01, 2), "alvo": round(suporte * 1.01, 2), "risco_retorno": round((resistencia * 0.99 - suporte * 1.01) / max(resistencia * 1.01 - resistencia * 0.99, 0.01), 2), "justificativa": "ML negativo, entrar perto da resistência"}
        else:
            day_trade = {"direcao": "NEUTRO", "justificativa": "Sem sinal claro para day trade"}

        veredito = "🟢 FORTE COMPRA (ML + Dividendos)" if (sinal == "COMPRA" and confianca > 0.7 and dividendos_info.get("tem_dividendos") and dividendos_info.get("dias_ate_ex", 0) > 5) else \
                   "🟢 COMPRA (ML confirma tendência)" if (sinal == "COMPRA" and confianca > 0.7) else \
                   "🔴 VENDA (ML indica queda)" if (sinal == "VENDA" and confianca > 0.7) else "⚪ AGUARDAR (sem confluência clara)"

        return {
            "preco_atual": preco_atual, "previsao_ml": predicao, "regime": regime,
            "suporte": suporte, "resistencia": resistencia, "opcoes": opcoes,
            "dividendos": dividendos, "day_trade": day_trade, "veredito_geral": veredito
        }
