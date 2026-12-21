# Analisador Fundamentalista de Ações

>     Plataforma completa de análise fundamentalista, técnica e quantitativa para ações brasileiras (B3) e americanas (NYSE/NASDAQ).

---

## Sobre o Projeto

O Analisador Fundamentalista é uma aplicação web construída com Streamlit que integra análise fundamentalista clássica (Bazin, Graham, Chowder), análise técnica (RSI, ATR, VWAP, MM200), precificação de opções (Black-Scholes-Merton, Merton Jump-Diffusion) e Machine Learning para previsão de tendências.
O projeto foi desenvolvido para auxiliar investidores na tomada de decisão, combinando dados ao vivo do Yahoo Finance com uma base embutida de +150 tickers e fallbacks inteligentes (Stooq) para garantir disponibilidade mesmo em ambientes cloud.

---

## Links de outros repositórios similares

| Recurso | Link |
| :--- | :--- |
| **Renda Variável** | Renda Variável com Python ([GitHub](https://github.com/anicetoestevam/RENDA-VARIAVEL-PYTHON)) |
| **Renda Fixa** | Renda Fixa com Python ([GitHub](https://github.com/anicetoestevam/RENDA-FIXA-COM-PYTHON)) |
| **Finanças Quantitativas** | Fórmulas e aplicações ([GitHub](https://github.com/anicetoestevam/FINANCAS-QUANTITATIVAS))|


---


## Abas
 1- Rankings & Garimpo

    TOP 20 Melhores Tetos de Preço por setor (Bazin 6% BR / 5% US)
    Garimpo de Mínimas: screening de tickers próximos do fundo com RSI, Drawdown ATH e Score composto
    Enriquecimento automático com Payout TTM e DPA médio de 6 anos via Yahoo Finance
    Comentário do analista com sugestões de carteira por faixa de capital (R$ 100 a R$ 5.000)


 
 2- Calendário MDI

    Resumo de pagamentos por mês com gráfico de barras
    Classificação: MENSAL | FREQUENTES (B/T) | MODERADAS (S/A)
    Expansores por mês com Top 3 de cada período
 
 3- Renda Todo Mês

    Carteira "Renda Todo Mês" — Top 3 por mês
    Cálculo do DY médio da carteira
    Relatório exportável em Excel
 
 4- Raio-X Individual

  Análise profunda de um ticker com:

    Radar de Volatilidade (Beta, Vol 30d/1y, Score de Risco)
    Estratégia de Compra Escalonada (3 níveis: Agressivo, Moderado, Conservador)
    Assimetria Bear & Bull com choques setoriais específicos
    Simulador de Renda Passiva (projeção 1/3/5/10 anos com DRIP)
    Parecer CNPI/CFA + Recomendação lógica
    Covered Call sugerida (real via Yahoo ou simulada via Black-Scholes)
    8 gráficos Plotly: Preço × Tetos, DPA Anual, Macro, Volatilidade, Qualidade, Fundamentos, Simulação
    Download de relatório completo em Excel


 
 5- Central de Opções

    Cadeia real de opções via Yahoo Finance (calls/puts ±10% do preço)
    Calculadora Black-Scholes interativa
    Greeks completos: Delta, Gamma, Theta/dia, Vega, Rho
    6 estratégias pré-montadas: Covered Call, Cash-Secured Put, Bull Call Spread, Bear Put Spread, Straddle, Iron Condor
    Mapa de Payoff com breakevens visuais
    IV Rank, IV Percentil, HV 30d e smile de volatilidade
 
 6- Minha Carteira

    Adição de posições (ticker + quantidade)
    Cálculo de valor atual, renda anual e DY líquido
    Calendário de dividendos mensal
    Meta de renda mensal com % de atingimento
 
 7- Comparador de Ativos

    Compare até 5 tickers lado a lado
    Métricas: DY Líq, Margem Teto, ROE, Payout, Volatilidade, Beta, Dív/EBITDA, CAGR 5y
    Gráfico comparativo + destaques automáticos
    
 8- Day Trade

    Análise intraday (1h) com VWAP, MM200, RSI(14), ATR(14)
    Gestão de risco automática (stop 2×ATR, posição máxima)
    Sinais de entrada: COMPRA/VENDA FORTE ou FRACA
    Suporte e resistência dinâmicos
 
 9- Payout & DPA

    Screening completo com filtros: PREMIUM, Teto Bazin, ROE mínimo
    Heatmap de mínimas anuais (últimos 4-6 anos)
    Score composto + veredito automático
    Gráficos: Preço vs Teto, Margem ao Teto, Mínimas Anuais
 
 10- ML em Tempo Real

    4 algoritmos: Gradient Boosting, Random Forest, KNN, Logistic Regression
    Validação temporal (TimeSeriesSplit) — sem data leakage
    Métricas: Acurácia, Precision, Recall, F1-Score, ROC-AUC
    Gráfico de importância das features + Matriz de Confusão
    Auto-retrain com detecção de regime de mercado (BULL/BEAR/LATERAL)
    
 11- Recomendações Inteligentes
 
   Sistema integrado que combina:

    Previsão ML + Regime de mercado
    Estratégia de opções sugerida
    Análise de dividendos (ex-date, valor)
    Setup de Day Trade (entrada, stop, alvo, R:R)
    Grade de Cotação completa com filtros por mercado/setor

---
## Stack Tecnológica
