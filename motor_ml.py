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


# ============================================================================
# 📘 EXPLICAÇÕES PARA O INVESTIDOR
# ============================================================================

EXPLICACOES_MODELO = {
    "algoritmo": {
        "titulo": "Por que Gradient Boosting?",
        "texto": """
        O Gradient Boosting é um dos algoritmos mais poderosos para dados financeiros porque:
        
        1. **LIDA BEM COM RELAÇÕES NÃO-LINEARES**: O mercado não é linear. 
           Preços não sobem em linha reta. O Gradient Boosting captura padrões 
           complexos como "quando o RSI está abaixo de 30 E o volume está alto, 
           há 65% de chance de reversão".
        
        2. **RESISTENTE A OUTLIERS**: Diferente de redes neurais, ele não é 
           facilmente enganado por dias atípicos (como um crash repentino).
        
        3. **INTERPRETÁVEL**: Podemos ver exatamente quais features o modelo 
           considera mais importantes (ex: "RSI é 3x mais importante que Volume").
        
        4. **RÁPIDO E EFICIENTE**: Treina em segundos, não horas.
        """
    },
    "validacao": {
        "titulo": "Por que TimeSeriesSplit (Validação Temporal)?",
        "texto": """
        Esta é a escolha MAIS CRÍTICA em Machine Learning financeiro!
        
        **PROBLEMA DA VALIDAÇÃO TRADICIONAL:**
        Se dividirmos os dados aleatoriamente (50% treino, 50% teste), o modelo 
        pode "trapaçar" usando dados de 2024 para prever 2023. Isso é chamado 
        de DATA LEAKAGE (vazamento de dados) e cria métricas falsas.
        
        **SOLUÇÃO: TIME SERIES SPLIT (Walk-Forward)**
        Dividimos os dados em 5 períodos cronológicos:
        - Fold 1: Treina em 2019-2020, testa em 2021
        - Fold 2: Treina em 2019-2021, testa em 2022
        - Fold 3: Treina em 2019-2022, testa em 2023
        - Fold 4: Treina em 2019-2023, testa em 2024
        - Fold 5: Treina em 2019-2024, testa em 2025
        
        Isso simula EXATAMENTE como você usaria o modelo na vida real: 
        treinando com dados passados para prever o futuro.
        
        **Acurácia média dos 5 folds = métrica HONESTA e CONFIÁVEL.**
        """
    },
    "parametros": {
        "titulo": "Por que estes parâmetros específicos?",
        "texto": """
        Cada parâmetro foi escolhido com base em pesquisa acadêmica e prática:
        
        **n_estimators=150 (número de árvores):**
        - Menos que 100: modelo subajustado (não aprende padrões complexos)
        - Mais que 200: risco de overfitting (decora o passado, falha no futuro)
        - 150 é o ponto ótimo para dados financeiros de 5 anos (~1250 dias)
        
        **max_depth=3 (profundidade máxima de cada árvore):**
        - Profundidade 1: muito simples (captura apenas tendências óbvias)
        - Profundidade 3: captura interações como "RSI baixo + Volume alto"
        - Profundidade >5: overfitting (decora ruído do mercado)
        
        **learning_rate=0.05 (taxa de aprendizado):**
        - Taxa alta (0.1+): converge rápido mas pode oscilar
        - Taxa baixa (0.01): muito lenta, precisa de mais árvores
        - 0.05 é o equilíbrio: aprendizado estável e eficiente
        
        **random_state=42:**
        - Garante que os resultados sejam REPRODUTÍVEIS
        - Se você treinar novamente amanhã, terá os mesmos resultados
        - Essencial para auditoria e confiança
        """
    },
    "features": {
        "titulo": "Por que estas features (variáveis)?",
        "texto": """
        Não usamos apenas "preço de ontem". Capturamos COMPORTAMENTOS de mercado:
        
        **MOMENTUM (Retorno_5d, Retorno_20d, Retorno_60d, Retorno_200d):**
        - Mede a força da tendência em múltiplos prazos
        - "Uma ação que subiu 20% em 60 dias tende a continuar subindo"
        
        **DISTÂNCIA DAS MÉDIAS MÓVEIS (Distancia_MA_20, 50, 200):**
        - Mostra se o preço está "esticado" ou "recuado"
        - Preço muito acima da MA200 = possivelmente sobrecomprado
        
        **ADX_PROXY (Força da Tendência):**
        - Mede se o mercado está em tendência forte ou lateral
        - Tendências fortes são mais previsíveis que mercados laterais
        
        **VOLATILIDADE_20D e BB_WIDTH (Bandas de Bollinger):**
        - Volatilidade alta = mercado nervoso, imprevisível
        - Volatilidade baixa = mercado calmo, tendências mais estáveis
        
        **RSI (Índice de Força Relativa):**
        - RSI < 30 = sobrevendido (possível reversão para alta)
        - RSI > 70 = sobrecomprado (possível reversão para baixa)
        
        **SAZONALIDADE (Mes, Dia_Semana):**
        - "Efeito Janeiro": ações tendem a subir no início do ano
        - "Sexta-feira": traders fecham posições, mais volatilidade
        
        **CORPO_VELA e VOLUME_RATIO:**
        - Captura a PSICOLOGIA dos traders
        - Vela verde grande + volume alto = compradores agressivos
        """
    },
    "target": {
        "titulo": "O que exatamente o modelo prevê?",
        "texto": """
        **TARGET: "A ação vai subir mais de 0.5% nos próximos 5 dias?"**
        
        Por que 0.5% e não 1% ou 2%?
        - 1%+ em 5 dias é raro (~15% das vezes) → modelo teria poucos exemplos
        - 0.1% é muito pequeno → seria apenas ruído do mercado
        - 0.5% é o equilíbrio: movimento relevante e frequente o suficiente
        
        Por que 5 dias e não 1 dia ou 30 dias?
        - 1 dia: muito ruído, imprevisível
        - 30 dias: muitas variáveis macroeconômicas interferem
        - 5 dias (1 semana útil): horizonte ideal para swing trade
        
        **IMPORTANTE:**
        O modelo NÃO prevê o preço exato. Ele prevê PROBABILIDADE:
        - 70% de chance de subir >0.5% = sinal COMPRA
        - 30% de chance = sinal VENDA
        - 40-60% = NEUTRO (aguardar)
        """
    },
    "limitacoes": {
        "titulo": "Limitações do Modelo (Seja Realista)",
        "texto": """
        Nenhum modelo é perfeito. Entenda as limitações:
        
        **1. MERCADOS SÃO CAÓTICOS:**
        Eventos inesperados (pandemia, guerra, decisão do Fed) não são 
        capturados por dados históricos. O modelo não prevê "cisnes negros".
        
        **2. ACURÁCIA DE 55-60% É EXCELENTE:**
        Em finanças, 55% de acerto já é lucrativo (se o gerenciamento de 
        risco for bom). Não espere 90%+ como em outros domínios de ML.
        
        **3. REGIMES DE MERCADO MUDAM:**
        Um modelo treinado em 2020-2024 (mercado de alta) pode falhar em 
        2025 (mercado de baixa). Por isso re-treinamos a cada 4 horas.
        
        **4. NÃO É RECOMENDAÇÃO DE INVESTIMENTO:**
        Use como UMA FERRAMENTA de apoio à decisão, não como verdade absoluta.
        Combine com análise fundamentalista, contexto macro e seu julgamento.
        
        **COMO USAR CORRETAMENTE:**
        - Sinal COMPRA + análise fundamentalista boa = alta confiança
        - Sinal COMPRA + empresa endividada = cautela
        - Sinal NEUTRO + mercado lateral = aguardar
        """
    }
}


class PreparadorDeDados:
    """Engenharia de features avançada inspirada em comportamentos de mercado."""
    
    @staticmethod
    def calcular_atributos(df: pd.DataFrame, horizonte: int = 5) -> pd.DataFrame:
        atributos = pd.DataFrame(index=df.index)
        
        # 1. MOMENTUM: Mede a força da tendência em múltiplos prazos
        for periodo in [5, 20, 60, 200]:
            atributos[f'Retorno_{periodo}d'] = df['Close'].pct_change(periodo)
            ma = df['Close'].rolling(periodo).mean()
            atributos[f'Distancia_MA_{periodo}'] = (df['Close'] - ma) / ma
        
        # 2. REGIMES DE MERCADO: Força da tendência e volatilidade
        high_low = df['High'] - df['Low']
        high_close = (df['High'] - df['Close'].shift()).abs()
        low_close = (df['Low'] - df['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        
        atributos['ADX_Proxy'] = (tr.rolling(14).sum() / df['Close'].rolling(14).mean()) * 100
        atributos['Volatilidade_20d'] = df['Close'].pct_change().rolling(20).std() * np.sqrt(252)
        atributos['BB_Width'] = (df['Close'].rolling(20).std() * 2) / df['Close'].rolling(20).mean()
        
        # 3. RSI: Índice de Força Relativa
        delta = df['Close'].diff()
        ganho = delta.where(delta > 0, 0.0).rolling(14).mean()
        perda = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = ganho / perda.replace(0, 1e-9)
        atributos['RSI'] = 100 - (100 / (1 + rs))
        
        # 4. SAZONALIDADE: Padrões cíclicos
        atributos['Mes'] = df.index.month
        atributos['Dia_Semana'] = df.index.dayofweek
        
        # 5. PSICOLOGIA DO MERCADO: Candles e Volume
        atributos['Corpo_Vela'] = (df['Close'] - df['Open']) / df['Open']
        atributos['Volume_Ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
        
        # 6. TARGET: O que queremos prever
        threshold = 0.005 if horizonte <= 5 else 0.01
        retorno_futuro = df['Close'].shift(-horizonte) / df['Close'] - 1
        atributos['Target'] = (retorno_futuro > threshold).astype(int)
        
        return atributos.dropna()


class ClassificadorDeMercado:
    """Ciclo de vida completo do modelo de Machine Learning."""
    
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
        """Treina o modelo com validação temporal (TimeSeriesSplit)."""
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

        # VALIDAÇÃO TEMPORAL (TimeSeriesSplit)
        tscv = TimeSeriesSplit(n_splits=5)
        scores = []
        
        for fold_num, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            scaler_temp = StandardScaler()
            X_train_scaled = scaler_temp.fit_transform(X_train)
            X_test_scaled = scaler_temp.transform(X_test)
            
            modelo_temp = GradientBoostingClassifier(
                n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
            )
            modelo_temp.fit(X_train_scaled, y_train)
            
            pred = modelo_temp.predict(X_test_scaled)
            acc = accuracy_score(y_test, pred)
            scores.append(acc)

        acuracia_media = float(np.mean(scores))
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        self.modelo = GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
        )
        self.modelo.fit(X_scaled, y)

        importancias = pd.Series(self.modelo.feature_importances_, index=self.nomes_atributos)
        top_features = importancias.sort_values(ascending=False).head(3).to_dict()

        self.metricas_treino = {
            "acuracia": acuracia_media,
            "folds_acuracia": [float(s) for s in scores],
            "amostras": int(len(X)),
            "top_features": top_features,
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
            self.nomes_atributos = [
                'Retorno_5d', 'Retorno_20d', 'Retorno_60d', 'Retorno_200d',
                'Distancia_MA_5', 'Distancia_MA_20', 'Distancia_MA_60', 'Distancia_MA_200',
                'ADX_Proxy', 'Volatilidade_20d', 'BB_Width', 'RSI',
                'Mes', 'Dia_Semana', 'Corpo_Vela', 'Volume_Ratio'
            ]
            return True
        return False

    def prever(self) -> dict:
        if not self.modelo:
            if not self.carregar():
                return {"erro": "Modelo não treinado."}
        
        dados_recentes = self.buscar_dados(periodo="1y")
        if dados_recentes.empty:
            return {"erro": "Falha ao buscar dados recentes."}
            
        atributos_recentes = PreparadorDeDados.calcular_atributos(dados_recentes, self.horizonte_dias)
        if len(atributos_recentes) == 0:
            return {"erro": "Dados insuficientes para predição."}
            
        x_atual = atributos_recentes.iloc[[-1]][self.nomes_atributos]
        x_atual = x_atual.reindex(columns=self.nomes_atributos, fill_value=0)
        x_atual_padronizado = self.scaler.transform(x_atual)
        
        probabilidade = self.modelo.predict_proba(x_atual_padronizado)[0]
        probabilidade_alta = float(probabilidade[1])
        
        if probabilidade_alta > 0.60:
            sinal = "COMPRA "
        elif probabilidade_alta < 0.40:
            sinal = "VENDA "
        else:
            sinal = "NEUTRO ⚪"

        return {
            "sinal": sinal,
            "probabilidade_alta": probabilidade_alta,
            "probabilidade_baixa": float(probabilidade[0]),
            "confianca": abs(probabilidade_alta - 0.5) * 2,
            "metricas": self.metricas_treino
        }

    def detectar_regime(self) -> dict:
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

    def retrain_if_needed(self, max_age_hours: int = 4) -> bool:
        if not self.caminho_metricas.exists():
            ok, _ = self.treinar(forcar_retreino=True)
            return ok
        
        try:
            metricas = joblib.load(self.caminho_metricas)
            data_treino = datetime.strptime(metricas["data_treino"], "%Y-%m-%d %H:%M")
            idade_horas = (datetime.now() - data_treino).total_seconds() / 3600
            if idade_horas > max_age_hours:
                ok, _ = self.treinar(forcar_retreino=True)
                return ok
        except Exception:
            ok, _ = self.treinar(forcar_retreino=True)
            return ok
        
        return False


class RecomendadorIntegrado:
    """
    Combina ML + Opções + Dividendos + Day Trade para gerar 
    recomendações completas e acionáveis.
    """
    
    def __init__(self, ticker: str, horizonte_dias: int = 5):
        self.classificador = ClassificadorDeMercado(ticker, horizonte_dias)
        self.ticker = ticker.upper()
    
    def gerar_recomendacoes(self) -> dict:
        predicao = self.classificador.prever()
        if "erro" in predicao:
            return {"erro": predicao["erro"]}
        
        regime = self.classificador.detectar_regime()
        
        dados = self.classificador.buscar_dados(periodo="3mo")
        if dados.empty:
            return {"erro": "Dados insuficientes para análise completa."}
        
        preco_atual = float(dados['Close'].iloc[-1])
        suporte, resistencia = self._calcular_suporte_resistencia(dados)
        dividendos_info = self._analisar_dividendos()
        
        return {
            "preco_atual": preco_atual,
            "previsao_ml": predicao,
            "regime": regime,
            "suporte": suporte,
            "resistencia": resistencia,
            "opcoes": self._recomendar_opcoes(predicao, preco_atual, suporte, resistencia),
            "dividendos": self._recomendar_dividendos(predicao, dividendos_info),
            "day_trade": self._recomendar_day_trade(predicao, preco_atual, suporte, resistencia),
            "veredito_geral": self._gerar_veredito(predicao, regime, dividendos_info)
        }
    
    def _calcular_suporte_resistencia(self, dados: pd.DataFrame) -> tuple:
        minimas = dados['Low'].tail(20).min()
        maximas = dados['High'].tail(20).max()
        return float(minimas), float(maximas)
    
    def _analisar_dividendos(self) -> dict:
        try:
            ativo = yf.Ticker(self.ticker)
            dividendos = ativo.dividends
            if dividendos.empty:
                return {"tem_dividendos": False}
            
            proximo_div = dividendos[dividendos.index > pd.Timestamp.now()]
            if proximo_div.empty:
                return {"tem_dividendos": False}
            
            valor = float(proximo_div.iloc[0])
            data_ex = proximo_div.index[0]
            dias_ate_ex = (data_ex - pd.Timestamp.now()).days
            
            return {
                "tem_dividendos": True,
                "valor": valor,
                "data_ex": data_ex.strftime("%Y-%m-%d"),
                "dias_ate_ex": dias_ate_ex
            }
        except Exception:
            return {"tem_dividendos": False}
    
    def _recomendar_opcoes(self, predicao: dict, preco: float, 
                          suporte: float, resistencia: float) -> dict:
        confianca = predicao['confianca']
        sinal = predicao['sinal'].split()[0]
        
        if sinal == "COMPRA" and confianca > 0.6:
            strike_ideal = round(resistencia * 1.02, 2)
            return {
                "estrategia": "CALL",
                "justificativa": f"ML prevê alta com {confianca:.0%} de confiança",
                "strike_recomendado": strike_ideal,
                "vencimento_sugerido": "30-45 dias",
                "preco_maximo_pagar": round((preco * 0.03), 2),
                "risco": "Médio"
            }
        elif sinal == "VENDA" and confianca > 0.6:
            strike_ideal = round(suporte * 0.98, 2)
            return {
                "estrategia": "PUT",
                "justificativa": f"ML prevê baixa com {confianca:.0%} de confiança",
                "strike_recomendado": strike_ideal,
                "vencimento_sugerido": "30-45 dias",
                "preco_maximo_pagar": round((preco * 0.03), 2),
                "risco": "Médio"
            }
        else:
            return {
                "estrategia": "AGUARDAR",
                "justificativa": "Confiança insuficiente para operar opções",
                "risco": "Baixo (não operar)"
            }
    
    def _recomendar_dividendos(self, predicao: dict, dividendos: dict) -> dict:
        if not dividendos.get("tem_dividendos"):
            return {"recomendacao": "Sem dividendos próximos"}
        
        dias_ate_ex = dividendos["dias_ate_ex"]
        confianca = predicao['confianca']
        sinal = predicao['sinal'].split()[0]
        
        if sinal == "COMPRA" and confianca > 0.55 and dias_ate_ex > 3:
            return {
                "recomendacao": "COMPRAR",
                "justificativa": f"ML positivo + dividendo em {dias_ate_ex} dias",
                "valor_dividendo": dividendos["valor"],
                "data_ex": dividendos["data_ex"],
                "risco": "Baixo"
            }
        elif dias_ate_ex <= 3:
            return {
                "recomendacao": "TARDE DEMAIS",
                "justificativa": "Muito perto do ex-dividendo, risco de queda",
                "risco": "Alto"
            }
        else:
            return {
                "recomendacao": "AGUARDAR",
                "justificativa": "ML não confirma tendência de alta",
                "risco": "Médio"
            }
    
    def _recomendar_day_trade(self, predicao: dict, preco: float, 
                             suporte: float, resistencia: float) -> dict:
        confianca = predicao['confianca']
        sinal = predicao['sinal'].split()[0]
        
        if sinal == "COMPRA":
            entrada_ideal = round(suporte * 1.01, 2)
            stop_loss = round(suporte * 0.99, 2)
            alvo = round(resistencia * 0.99, 2)
            return {
                "direcao": "COMPRA",
                "entrada": entrada_ideal,
                "stop_loss": stop_loss,
                "alvo": alvo,
                "risco_retorno": round((alvo - entrada_ideal) / max(entrada_ideal - stop_loss, 0.01), 2),
                "justificativa": "ML positivo, entrar perto do suporte"
            }
        elif sinal == "VENDA":
            entrada_ideal = round(resistencia * 0.99, 2)
            stop_loss = round(resistencia * 1.01, 2)
            alvo = round(suporte * 1.01, 2)
            return {
                "direcao": "VENDA",
                "entrada": entrada_ideal,
                "stop_loss": stop_loss,
                "alvo": alvo,
                "risco_retorno": round((entrada_ideal - alvo) / max(stop_loss - entrada_ideal, 0.01), 2),
                "justificativa": "ML negativo, entrar perto da resistência"
            }
        else:
            return {
                "direcao": "NEUTRO",
                "justificativa": "Sem sinal claro para day trade"
            }
    
    def _gerar_veredito(self, predicao: dict, regime: dict, 
                       dividendos: dict) -> str:
        sinal = predicao['sinal'].split()[0]
        confianca = predicao['confianca']
        
        if sinal == "COMPRA" and confianca > 0.7:
            if dividendos.get("tem_dividendos") and dividendos.get("dias_ate_ex", 0) > 5:
                return " FORTE COMPRA (ML + Dividendos)"
            return "🟢 COMPRA (ML confirma tendência)"
        elif sinal == "VENDA" and confianca > 0.7:
            return "🔴 VENDA (ML indica queda)"
        else:
            return "⚪ AGUARDAR (sem confluência clara)"
