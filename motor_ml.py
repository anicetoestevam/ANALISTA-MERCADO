import os
import time
import numpy as np
import pandas as pd
import yfinance as yf
import joblib
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
from data_sources import buscar_dados_inteligente

DIRETORIO_CACHE = Path.home() / ".cache_analisador_ml"
DIRETORIO_CACHE.mkdir(parents=True, exist_ok=True)

EXPLICACOES_MODELO = {
    "algoritmos": {
        "titulo": "🤖 Por que Múltiplos Algoritmos?",
        "texto": """
        **Gradient Boosting**: Excelente para relações não-lineares, resistente a outliers.
        **Random Forest**: Combina múltiplas árvores de decisão, reduz overfitting.
        **KNN (K-Nearest Neighbors)**: Classifica baseado nos 'K' exemplos mais similares.
        **Logistic Regression**: Simples e interpretável, bom para baseline.
        Usamos **ensemble** (votação) para combinar as previsões e aumentar a confiança.
        """
    },
    "validacao": {
        "titulo": "📊 Validação Temporal (TimeSeriesSplit)",
        "texto": """
        Dados financeiros têm ordem temporal importante. Não podemos usar dados futuros para prever o passado!
        **TimeSeriesSplit**: Divide os dados em folds cronológicos, garantindo que o modelo só veja dados anteriores ao teste.
        Isso simula o uso real do modelo no mercado.
        """
    },
    "metricas": {
        "titulo": "📈 Métricas de Avaliação",
        "texto": """
        **Acurácia**: % de previsões corretas (pode ser enganosa em dados desbalanceados).
        **Precision**: Das previsões positivas, quantas estavam corretas? (evita falsos positivos).
        **Recall**: Dos casos positivos reais, quantos o modelo encontrou? (evita falsos negativos).
        **F1-Score**: Média harmônica entre Precision e Recall.
        **ROC-AUC**: Área sob a curva ROC. 0.5 = aleatório, 1.0 = perfeito.
        """
    },
    "features": {
        "titulo": " Features (Variáveis) Usadas",
        "texto": """
        **Momentum**: Retornos em 5, 20, 60, 200 dias.
        **Distância de Médias**: Quão longe o preço está das MMs.
        **Volatilidade**: ATR, Bandas de Bollinger, Desvio Padrão.
        **RSI**: Índice de Força Relativa (sobrecompra/sobrevenda).
        **Volume**: Ratio de volume vs média.
        **Sazonalidade**: Mês e dia da semana.
        """
    },
    "limitacoes": {
        "titulo": "⚠️ Limitações do Modelo",
        "texto": """
        1. **Acurácia de 55-65%** já é excelente em finanças (mercado é eficiente).
        2. **Não prevê cisnes negros** (eventos extremos inesperados).
        3. **Overfitting**: Modelo pode memorizar padrões passados que não se repetem.
        4. **Regime de mercado muda**: O que funcionou em 2020 pode não funcionar em 2024.
        Use como **ferramenta de apoio**, nunca como única fonte de decisão!
        """
    }
}

class PreparadorDeDados:
    @staticmethod
    def calcular_atributos(df: pd.DataFrame, horizonte: int = 5) -> pd.DataFrame:
        """Calcula todas as features para o modelo"""
        atributos = pd.DataFrame(index=df.index)
        
        for periodo in [5, 20, 60, 200]:
            atributos[f'Retorno_{periodo}d'] = df['Close'].pct_change(periodo)
        
        for periodo in [5, 20, 60, 200]:
            ma = df['Close'].rolling(periodo).mean()
            atributos[f'Distancia_MA_{periodo}'] = (df['Close'] - ma) / ma
        
        high_low = df['High'] - df['Low']
        high_close = (df['High'] - df['Close'].shift()).abs()
        low_close = (df['Low'] - df['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atributos['ATR_14d'] = tr.rolling(14).mean()
        atributos['ADX_Proxy'] = (tr.rolling(14).sum() / df['Close'].rolling(14).mean()) * 100
        
        bb_media = df['Close'].rolling(20).mean()
        bb_std = df['Close'].rolling(20).std()
        atributos['BB_Width'] = (bb_std * 2) / bb_media
        atributos['BB_Position'] = (df['Close'] - (bb_media - 2*bb_std)) / (4*bb_std)
        
        atributos['Volatilidade_20d'] = df['Close'].pct_change().rolling(20).std() * np.sqrt(252)
        atributos['Volatilidade_60d'] = df['Close'].pct_change().rolling(60).std() * np.sqrt(252)
        
        delta = df['Close'].diff()
        ganho = delta.where(delta > 0, 0.0).rolling(14).mean()
        perda = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = ganho / perda.replace(0, 1e-9)
        atributos['RSI'] = 100 - (100 / (1 + rs))
        
        ema_12 = df['Close'].ewm(span=12).mean()
        ema_26 = df['Close'].ewm(span=26).mean()
        atributos['MACD'] = ema_12 - ema_26
        atributos['MACD_Signal'] = atributos['MACD'].ewm(span=9).mean()
        
        atributos['Volume_Ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
        atributos['Volume_Trend'] = df['Volume'].rolling(5).mean() / df['Volume'].rolling(20).mean()
        
        atributos['Mes'] = df.index.month
        atributos['Dia_Semana'] = df.index.dayofweek
        atributos['Trimestre'] = df.index.quarter
        
        atributos['Corpo_Vela'] = (df['Close'] - df['Open']) / df['Open']
        atributos['Sombra_Superior'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / df['Open']
        atributos['Sombra_Inferior'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / df['Open']
        
        threshold = 0.005 if horizonte <= 5 else 0.01
        retorno_futuro = df['Close'].shift(-horizonte) / df['Close'] - 1
        atributos['Target'] = (retorno_futuro > threshold).astype(int)
        
        return atributos.dropna()


class ClassificadorDeMercado:
    def __init__(self, ticker: str, horizonte_dias: int = 5):
        self.ticker = ticker.upper().strip()
        # Garante sufixo .SA para ações brasileiras
        if not self.ticker.endswith(".SA") and any(c.isdigit() for c in self.ticker):
            self.ticker = self.ticker + ".SA"
        self.horizonte_dias = horizonte_dias
        self.caminho_modelo = DIRETORIO_CACHE / f"{self.ticker}_modelo_v2.joblib"
        self.caminho_scaler = DIRETORIO_CACHE / f"{self.ticker}_scaler_v2.joblib"
        self.caminho_metricas = DIRETORIO_CACHE / f"{self.ticker}_metricas_v2.joblib"
        self.modelos = {}
        self.scaler = None
        self.nomes_atributos = None
        self.metricas_treino = {}
    
    def buscar_dados(self, periodo: str = "5y", intervalo: str = "1d") -> pd.DataFrame:
        """Busca dados históricos com tratamento de erro"""
        try:
            df = buscar_dados_inteligente(self.ticker, periodo=periodo, intervalo=intervalo)
            return df if df is not None and not df.empty else pd.DataFrame()
        except Exception as e:
            print(f"Erro ao buscar dados de {self.ticker}: {e}")
            return pd.DataFrame()
    
    def treinar(self, forcar_retreino: bool = False) -> tuple:
        """Treina múltiplos algoritmos e retorna métricas completas"""
        if self.caminho_modelo.exists() and not forcar_retreino:
            return self.carregar()
        
        dados = self.buscar_dados(periodo="5y")
        
        # Reduzido para 200 dias (~1 ano de pregão brasileiro)
        if dados.empty or len(dados) < 200:
            return False, {"erro": f"Dados históricos insuficientes (encontrados {len(dados)} dias, mínimo 200)."}
        
        df_completo = PreparadorDeDados.calcular_atributos(dados, self.horizonte_dias)
        self.nomes_atributos = [col for col in df_completo.columns if col != 'Target']
        X = df_completo[self.nomes_atributos]
        y = df_completo['Target']
        
        if len(X) < 150:
            return False, {"erro": "Amostras válidas insuficientes após limpeza."}
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        tscv = TimeSeriesSplit(n_splits=5)
        modelos_config = {
            'Gradient_Boosting': GradientBoostingClassifier(
                n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
            ),
            'Random_Forest': RandomForestClassifier(
                n_estimators=100, max_depth=5, random_state=42, n_jobs=-1
            ),
            'KNN': KNeighborsClassifier(n_neighbors=5, weights='distance'),
            'Logistic_Regression': LogisticRegression(max_iter=1000, random_state=42)
        }
        
        resultados = {}
        for nome, modelo in modelos_config.items():
            scores_acuracia = []
            scores_precision = []
            scores_recall = []
            scores_f1 = []
            y_test_all = []
            y_pred_all = []
            y_prob_all = []
            
            for train_idx, test_idx in tscv.split(X_scaled):
                X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                
                modelo.fit(X_train, y_train)
                y_pred = modelo.predict(X_test)
                y_prob = modelo.predict_proba(X_test)[:, 1] if hasattr(modelo, 'predict_proba') else y_pred
                
                scores_acuracia.append(accuracy_score(y_test, y_pred))
                scores_precision.append(precision_score(y_test, y_pred, zero_division=0))
                scores_recall.append(recall_score(y_test, y_pred, zero_division=0))
                scores_f1.append(f1_score(y_test, y_pred, zero_division=0))
                
                y_test_all.extend(y_test)
                y_pred_all.extend(y_pred)
                y_prob_all.extend(y_prob)
            
            try:
                roc_auc = roc_auc_score(y_test_all, y_prob_all)
            except:
                roc_auc = 0.5
            
            resultados[nome] = {
                'acuracia_media': float(np.mean(scores_acuracia)),
                'acuracia_folds': [float(s) for s in scores_acuracia],
                'precision': float(np.mean(scores_precision)),
                'recall': float(np.mean(scores_recall)),
                'f1_score': float(np.mean(scores_f1)),
                'roc_auc': float(roc_auc),
                'confusion_matrix': confusion_matrix(y_test_all, y_pred_all).tolist()
            }
            
            modelo_final = type(modelo)(**modelo.get_params())
            modelo_final.fit(X_scaled, y)
            self.modelos[nome] = modelo_final
        
        if 'Gradient_Boosting' in self.modelos:
            importancias = pd.Series(
                self.modelos['Gradient_Boosting'].feature_importances_,
                index=self.nomes_atributos
            )
            top_features = importancias.sort_values(ascending=False).head(5).to_dict()
        else:
            top_features = {}
        
        self.metricas_treino = {
            'data_treino': datetime.now().strftime("%Y-%m-%d %H:%M"),
            'amostras': int(len(X)),
            'horizonte_dias': self.horizonte_dias,
            'resultados_modelos': resultados,
            'top_features': top_features,
            'nomes_atributos': self.nomes_atributos,
            'explicacoes': EXPLICACOES_MODELO
        }
        
        joblib.dump(self.modelos, self.caminho_modelo)
        joblib.dump(self.scaler, self.caminho_scaler)
        joblib.dump(self.metricas_treino, self.caminho_metricas)
        
        return True, self.metricas_treino.copy()
    
    def carregar(self) -> tuple:
        """Carrega modelos salvos"""
        if self.caminho_modelo.exists() and self.caminho_metricas.exists():
            self.modelos = joblib.load(self.caminho_modelo)
            self.scaler = joblib.load(self.caminho_scaler)
            self.metricas_treino = joblib.load(self.caminho_metricas)
            self.nomes_atributos = self.metricas_treino.get('nomes_atributos', [])
            return True, self.metricas_treino
        return False, {"erro": "Modelo não encontrado."}
    
    def prever(self) -> dict:
        """Faz previsão usando ensemble (votação) dos modelos"""
        if not self.modelos:
            ok, _ = self.carregar()
            if not ok:
                return {"erro": "Modelo não treinado."}
        
        dados_recentes = self.buscar_dados(periodo="1y")
        if dados_recentes.empty:
            return {"erro": "Falha ao buscar dados recentes."}
        
        atributos_recentes = PreparadorDeDados.calcular_atributos(dados_recentes, self.horizonte_dias)
        if len(atributos_recentes) == 0:
            return {"erro": "Dados insuficientes para predição."}
        
        x_atual = atributos_recentes.iloc[[-1]][self.nomes_atributos]
        x_atual = x_atual.reindex(columns=self.nomes_atributos, fill_value=0.0)
        x_atual_scaled = self.scaler.transform(x_atual.values)
        
        probabilidades = []
        for nome, modelo in self.modelos.items():
            if hasattr(modelo, 'predict_proba'):
                prob = modelo.predict_proba(x_atual_scaled)[0, 1]
                probabilidades.append(prob)
        
        if not probabilidades:
            return {"erro": "Nenhum modelo gerou probabilidade."}
        
        probabilidade_alta = float(np.mean(probabilidades))
        confianca = abs(probabilidade_alta - 0.5) * 2
        
        if probabilidade_alta > 0.60:
            sinal = "COMPRA 🟢"
        elif probabilidade_alta < 0.40:
            sinal = "VENDA 🔴"
        else:
            sinal = "NEUTRO "
        
        return {
            "sinal": sinal,
            "probabilidade_alta": probabilidade_alta,
            "probabilidade_baixa": 1 - probabilidade_alta,
            "confianca": confianca,
            "metricas": self.metricas_treino
        }
    
    def detectar_regime(self) -> dict:
        """Detecta o regime de mercado atual"""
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
    
    def retrain_if_needed(self, max_age_hours: int = 24) -> bool:
        """Retreina o modelo se ele for mais antigo que max_age_hours."""
        if not self.caminho_metricas.exists():
            return self.treinar(forcar_retreino=True)[0]
        
        last_modified = os.path.getmtime(self.caminho_metricas)
        current_time = time.time()
        age_hours = (current_time - last_modified) / 3600.0
        
        if age_hours > max_age_hours:
            return self.treinar(forcar_retreino=True)[0]
        return False

    def gerar_grafico_feature_importance(self) -> str:
        """Gera gráfico de importância das features"""
        if 'top_features' not in self.metricas_treino:
            return ""
        
        features = self.metricas_treino['top_features']
        nomes = list(features.keys())
        valores = list(features.values())
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, len(nomes)))
        bars = ax.barh(nomes[::-1], valores[::-1], color=colors[::-1])
        ax.set_xlabel('Importância')
        ax.set_title('Top 5 Features Mais Importantes')
        ax.grid(axis='x', alpha=0.3)
        
        for bar, val in zip(bars, valores[::-1]):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2, 
                   f'{val:.3f}', va='center', ha='left')
        
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        return f"data:image/png;base64,{img_base64}"
    
    def gerar_grafico_confusion_matrix(self) -> str:
        """Gera matriz de confusão do melhor modelo"""
        if 'resultados_modelos' not in self.metricas_treino:
            return ""
        
        melhor_modelo = max(
            self.metricas_treino['resultados_modelos'].items(),
            key=lambda x: x[1]['f1_score']
        )
        nome_modelo, metricas = melhor_modelo
        cm = np.array(metricas['confusion_matrix'])
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Não Sobe', 'Sobe'],
                   yticklabels=['Não Sobe', 'Sobe'],
                   ax=ax)
        ax.set_xlabel('Previsto')
        ax.set_ylabel('Real')
        ax.set_title(f'Matriz de Confusão - {nome_modelo.replace("_", " ")}')
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        return f"data:image/png;base64,{img_base64}"

class RecomendadorIntegrado:
    """Sistema integrado que combina ML com análise técnica e fundamentalista"""
    def __init__(self, ticker: str, horizonte_dias: int = 5):
        self.classificador = ClassificadorDeMercado(ticker, horizonte_dias)
        self.ticker = ticker.upper()
    
    def gerar_recomendacoes(self) -> dict:
        """Gera recomendações completas integrando ML, opções, dividendos e day trade"""
        predicao = self.classificador.prever()
        if "erro" in predicao:
            return {"erro": predicao["erro"]}
        
        regime = self.classificador.detectar_regime()
        dados = self.classificador.buscar_dados(periodo="3mo")
        if dados.empty:
            return {"erro": "Dados insuficientes para análise completa."}
        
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
            opcoes = {
                "estrategia": "CALL",
                "justificativa": f"ML prevê alta com {confianca:.0%} de confiança",
                "strike_recomendado": round(resistencia * 1.02, 2),
                "vencimento_sugerido": "30-45 dias",
                "preco_maximo_pagar": round(preco_atual * 0.03, 2),
                "risco": "Médio"
            }
        elif sinal == "VENDA" and confianca > 0.6:
            opcoes = {
                "estrategia": "PUT",
                "justificativa": f"ML prevê baixa com {confianca:.0%} de confiança",
                "strike_recomendado": round(suporte * 0.98, 2),
                "vencimento_sugerido": "30-45 dias",
                "preco_maximo_pagar": round(preco_atual * 0.03, 2),
                "risco": "Médio"
            }
        else:
            opcoes = {
                "estrategia": "AGUARDAR",
                "justificativa": "Confiança insuficiente para operar opções",
                "risco": "Baixo (não operar)"
            }
        
        if not dividendos_info.get("tem_dividendos"):
            dividendos = {
                "recomendacao": "Sem dividendos próximos",
                "risco": "N/A",
                "justificativa": "Ativo não possui dividendos programados."
            }
        elif sinal == "COMPRA" and confianca > 0.55 and dividendos_info["dias_ate_ex"] > 3:
            dividendos = {
                "recomendacao": "COMPRAR",
                "justificativa": f"ML positivo + dividendo em {dividendos_info['dias_ate_ex']} dias",
                "valor_dividendo": dividendos_info["valor"],
                "data_ex": dividendos_info["data_ex"],
                "risco": "Baixo"
            }
        elif dividendos_info["dias_ate_ex"] <= 3:
            dividendos = {
                "recomendacao": "TARDE DEMAIS",
                "justificativa": "Muito perto do ex-dividendo, risco de queda",
                "risco": "Alto"
            }
        else:
            dividendos = {
                "recomendacao": "AGUARDAR",
                "justificativa": "ML não confirma tendência de alta",
                "risco": "Médio"
            }
        
        if sinal == "COMPRA":
            day_trade = {
                "direcao": "COMPRA",
                "entrada": round(suporte * 1.01, 2),
                "stop_loss": round(suporte * 0.99, 2),
                "alvo": round(resistencia * 0.99, 2),
                "risco_retorno": round(
                    (resistencia * 0.99 - suporte * 1.01) / max(suporte * 1.01 - suporte * 0.99, 0.01), 2
                ),
                "justificativa": "ML positivo, entrar perto do suporte"
            }
        elif sinal == "VENDA":
            day_trade = {
                "direcao": "VENDA",
                "entrada": round(resistencia * 0.99, 2),
                "stop_loss": round(resistencia * 1.01, 2),
                "alvo": round(suporte * 1.01, 2),
                "risco_retorno": round(
                    (resistencia * 0.99 - suporte * 1.01) / max(resistencia * 1.01 - resistencia * 0.99, 0.01), 2
                ),
                "justificativa": "ML negativo, entrar perto da resistência"
            }
        else:
            day_trade = {
                "direcao": "NEUTRO",
                "justificativa": "Sem sinal claro para day trade"
            }
        
        if sinal == "COMPRA" and confianca > 0.7 and dividendos_info.get("tem_dividendos") and dividendos_info.get("dias_ate_ex", 0) > 5:
            veredito = "🟢 FORTE COMPRA (ML + Dividendos)"
        elif sinal == "COMPRA" and confianca > 0.7:
            veredito = "🟢 COMPRA (ML confirma tendência)"
        elif sinal == "VENDA" and confianca > 0.7:
            veredito = "🔴 VENDA (ML indica queda)"
        else:
            veredito = "⚪ AGUARDAR (sem confluência clara)"
        
        return {
            "preco_atual": preco_atual,
            "previsao_ml": predicao,
            "regime": regime,
            "suporte": suporte,
            "resistencia": resistencia,
            "opcoes": opcoes,
            "dividendos": dividendos,
            "day_trade": day_trade,
            "veredito_geral": veredito
        }
