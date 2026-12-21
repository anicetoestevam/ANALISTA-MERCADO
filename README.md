# Analisador Fundamentalista de Ações

>  Plataforma completa de análise fundamentalista, técnica e quantitativa para ações brasileiras (B3) e americanas (NYSE/NASDAQ).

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

## Estrutura do Projeto
```

ANALISTA-MERCADO/
├── bsm/                    # Biblioteca local de opções
│   ├── __init__.py
│   ├── types.py            # Value Objects (Contract, Market, OptionKind)
│   ├── pricing.py          # Black-Scholes + d1/d2
│   ├── greeks.py           # Delta, Gamma, Theta, Vega, Rho
│   ├── implied.py          # Volatilidade implícita (Brent)
│   ├── merton.py           # Jump-Diffusion + smile
│   ├── bounds.py           # Limites de preço
│   ├── normal.py           # CDF/PDF normal custom
│   ├── roots.py            # Método de Brent
│   └── _numeric.py         # Utilitários numéricos
└── README.md
├── app.py                  # Aplicação principal (11 abas)
├── base_ativos.py          # Base embutida de +150 tickers BR/US
├── data_sources.py         # Fontes de dados com fallback inteligente
├── motor_ml.py             # ClassificadorDeMercado + RecomendadorIntegrado
├── motor_opcoes.py         # BuscadorDadosOpcoes + CalculadoraOpcoes + ModeloMerton
├── requirements.txt        # Dependências (sem pins rígidos)
├── teste_bsm_app.py

```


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

| Camada | Tecnologia |
|---|---|
| Frontend | Streamlit 1.68+ |
| Dados ao vivo | Yahoo Finance (yfinance) + Stooq (fallback) |
| APIs pagas | Polygon.io, ThetaData (opcionais via secrets.toml) |
| Visualização | Plotly, Matplotlib, Seaborn |
| ML | scikit-learn, joblib |
| Opções | BSM local (Black-Scholes-Merton + Merton Jump-Diffusion) |
| Cache | @st.cache_data com TTL dinâmico |
| Deploy | Streamlit Cloud (gratuito) |


---
## Instalação do app e Deploy

1- Local

- Clone o repositório
  
        git clone https://github.com/anicetoestevam/ANALISTA-MERCADO.git
        cd ANALISTA-MERCADO

- Crie ambiente virtual

  
      python -m venv venv
      source venv/bin/activate  # Linux/Mac
      venv\Scripts\activate     # Windows

- Instale dependências

  
      pip install -r requirements.txt

- Execute

      streamlit run app.py


2- Streamlit Cloud (gratuito)


> O app detecta automaticamente bloqueios de IP do Yahoo no cloud e ativa o fallback Stooq. Então podes ter dificuldade ao rodar o código (coloque a versão 11 do python nas configurações avançadas). Siga esse passo a passo:

> (https://share.streamlit.io/--> Create app --> Deploy GitHub --> "Coloque seu repositório GitHub" (branch 'main', Main file path 'app.py') --> Deploy

 ---
## Base de Dados

- O projeto inclui +150 tickers pré-configurados com preço, teto Bazin, DPA projetivo, DY, frequência e categoria:
- Brasil (B3): TAEE11, BBSE3, ITSA4, VALE3, BBDC4, SANB11, VIVT3, B3SA3, KLBN11, SAPR11, entre outros.
- EUA: O (Realty Income), JPM, AAPL, MSFT, JNJ, KO, PG, XOM, CVX, NEE, T, VZ, EPD, MAIN, ARCC, entre outros.
- Organizados por setores: Bancos, Energia, Seguros, Saneamento, Telecom, REITs, Utilities, High Yield, MLPs, BDCs.

 ---
## Metodologias Implementadas

| Método | Aplicação |
|---|---|
| Teto Bazin | DPA médio 6y / 6% (BR) ou 5% (US) |
| Valor Graham | √(22.5 × LPA × VPA) |
| Chowder Score | DY projetivo + CAGR 5y (US) |
| Gordon Growth | DPA / (10% - g) |
| Black-Scholes | Precificação de opções europeias |
| Merton Jump-Diffusion | Smile de volatilidade com saltos |
| RSI(14) | Sobrecompra/sobrevenda |
| ATR(14) | Volatilidade e stops |
| VWAP | Preço médio ponderado por volume |
| TimeSeriesSplit | Validação temporal de ML |

 ---
## Exemplo de Uso


 No Raio-X Individual, digite na sidebar:
 Ticker: TAEE11

 O app retornará:
 - Preço: R$ 39,90 | Teto Bazin: R$ 53,69
 - DY Projetivo: 8,06% | DPA: R$ 3,22
 - Veredito: MUITO ATRATIVO (6/6 pontos)
 - Níveis de compra: N1 R$ 38,70 | N2 R$ 41,90 | N3 R$ 53,69
 - Covered Call sugerida: Strike R$ 41,90, prêmio R$ 1,20 (3,01%)


---
## Orientação

Este projeto é estritamente educacional e não constitui recomendação de investimento.

    Os dados do Yahoo Finance podem ter atraso de 15-20 minutos
    Preços da base de dados são referenciais e devem ser atualizados
    Modelos de ML têm acurácia típica de 55-65% em finanças (mercado eficiente)
    Opções são instrumentos de alto risco — use apenas com conhecimento adequado
    Consulte um assessor de investimentos certificado (CNPI/CFA) antes de operar

## 📜 Licença e Atribuição

Material desenvolvido a partir de bibliografias, sendo destinado exclusivamente para fins educacionais e de capacitação profissional.
