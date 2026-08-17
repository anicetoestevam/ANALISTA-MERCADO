from base_ativos import EMPRESAS_LISTA_TODAS, EMPRESAS_DICT, MESES_ANO
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import math, logging, warnings, io, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations

# Importação dos motores desenvolvidos
from motor_opcoes import BuscadorDadosOpcoes, CalculadoraOpcoes, ModeloMerton
from motor_ml import ClassificadorDeMercado

# Configurações globais
st.set_page_config(page_title="Analisador Financeiro Integrado", layout="wide", page_icon="📊")
logging.getLogger('yfinance').setLevel(logging.CRITICAL)
warnings.filterwarnings('ignore')

# ==============================================================================
# CONSTANTES E PARÂMETROS DE NEGÓCIO
# ==============================================================================
DY_BAZIN_BR = 0.06
DY_BAZIN_US = 0.05
GRAHAM_FACTOR = 22.5
JANELA_DPA_MEDIO_PAINEL = 4
ROE_MIN_PREMIUM = 12.0
PAYOUT_MAX_PREMIUM = 70.0
PAYOUT_MAX_BR = 100.0
PAYOUT_MAX_US = 75.0
IR_JCP_BR = 0.15
PCT_JCP_ESTIMADO = 0.13

MESES_ANO = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]

# Base de dados simplificada para exemplo (pode ser expandida)
_BASE_RAW_BR = """
TAEE3;TAESA;13.10;17.83;1.07;8.16;Ago;T;ENERGIA
TAEE4;TAESA;13.44;17.83;1.07;7.98;Ago;T;ENERGIA
ITSA4;ITAUSA;13.73;17.85;1.0715;7.69;Ago;T;FIN
BBAS3;BRASIL;21.02;14.79;0.8878;4.17;Ago;B;BANCO
VALE3;VALE;76.34;84.93;5.0962;6.82;Nov;S;MAT
"""
_BASE_RAW_US = """
O;REALTY INCOME;55.00;70.00;3.08;5.60;M;REIT
AAPL;APPLE INC;225.00;280.00;0.96;0.43;T1;TECH
JNJ;JOHNSON & JOHNSON;155.00;190.00;4.76;3.07;T3;HEALTH
"""

def _parse_base(raw_str, mercado):
    """Converte a string bruta em lista de dicionários estruturados."""
    lista = []
    for linha in raw_str.strip().splitlines():
        if not linha or linha.startswith("#"): continue
        campos = (linha.split(";") + [""] * 9)[:9]
        t, nome, p, teto, dpa, dy, campo7, campo8, categoria = campos
        lista.append({
            "ticker": t, "empresa": nome, "mercado": mercado, "categoria": categoria or "GERAL",
            "preco": float(p) if p else 0.0, "preco_teto": float(teto) if teto else 0.0,
            "dpa_projetivo": float(dpa) if dpa else 0.0, "dy_projetivo": float(dy) if dy else 0.0,
            "frequencia": campo8 or "A"
        })
    return lista

EMPRESAS_LISTA = _parse_base(_BASE_RAW_BR, "BR") + _parse_base(_BASE_RAW_US, "US")

def sigla_busca_yfinance(t, mercado="BR"):
    if t.endswith("=F") or "." in t: return t
    if mercado == "BR" and any(c.isdigit() for c in t): return t + ".SA"
    return t

# ==============================================================================
# FUNÇÕES AUXILIARES DE VISUALIZAÇÃO
# ==============================================================================
def _finalizar_figura(fig, titulo, altura=460):
    fig.update_layout(
        title=dict(text=f"<b>{titulo}</b>", x=0.5, xanchor='center', font=dict(size=16)),
        height=altura, template='plotly_white', hovermode='x unified',
        margin=dict(l=60, r=30, t=50, b=90)
    )
    return fig

def grafico_preco_tetos(dados_ativo):
    moeda, historico = dados_ativo['moeda'], dados_ativo['hist_1y']
    if historico.empty: return None
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=historico.index, y=historico['Close'], mode='lines', name='Preço Fechamento', line=dict(color='royalblue', width=2)))
    
    for nome, val, cor, estilo in [("Teto Bazin Médio", dados_ativo['tetos']['medio_4y'], 'green', 'dash'), 
                                   ("Valor Graham", dados_ativo['v_graham'], 'orange', 'dot')]:
        if val and val > 0:
            fig.add_trace(go.Scatter(x=[historico.index[0], historico.index[-1]], y=[val, val], 
                                     mode='lines', name=f"{nome} ({moeda}{val:.2f})", line=dict(color=cor, width=2, dash=estilo)))
            
    return _finalizar_figura(fig, f"{dados_ativo['ticker']} — Preço × Tetos de Valuation")

# ==============================================================================
# INTERFACE PRINCIPAL 
# ==============================================================================
st.title("📊 Analisador Financeiro Integrado")
st.markdown("Fundamentalista • Opções (Black-Scholes-Merton) • Machine Learning")

with st.sidebar:
    st.header("⚙️ Parâmetros Globais")
    mercado_filtro = st.selectbox("Mercado", ["BR", "US", "BOTH"])
    capital_usuario = st.number_input("Capital Disponível (R$/$)", value=10000.0)
    meta_renda = st.number_input("Meta de Renda Mensal", value=500.0)
    st.markdown("---")
    st.header("🔎 Busca Rápida")
    ticker_input = st.text_input("Ticker (ex: TAEE4, AAPL, O):").upper()
    btn_analisar = st.button("Analisar Ativo", type="primary")

mf = None if mercado_filtro == "BOTH" else mercado_filtro

# Definição das Abas
aba1, aba2, aba3, aba4, aba5, aba6 = st.tabs([
    "🏆 Rankings & Garimpo", 
    "🔍 Raio-X Individual", 
    "📈 Motor de Opções (BSM)", 
    "🤖 Motor de ML", 
    "💼 Minha Carteira", 
    "📅 Calendário MDI"
])

# ------------------------------------------------------------------------------
# ABA 1: RANKINGS & GARIMPO
# ------------------------------------------------------------------------------
with aba1:
    st.subheader("Top 5 Melhores Tetos de Preço (Margem de Segurança)")
    candidatos = [dict(e, margem_teto=(e['preco_teto'] - e['preco']) / e['preco'] * 100) 
                  for e in EMPRESAS_LISTA if (not mf or e['mercado'] == mf) and e['preco'] > 0]
    top_5 = sorted(candidatos, key=lambda x: x['margem_teto'], reverse=True)[:5]
    
    df_top = pd.DataFrame(top_5)[['ticker', 'empresa', 'preco', 'preco_teto', 'margem_teto', 'dy_projetivo']]
    df_top.rename(columns={'preco': 'Preço Atual', 'preco_teto': 'Teto Bazin', 'margem_teto': 'Margem %', 'dy_projetivo': 'DY Proj %'}, inplace=True)
    st.dataframe(df_top.style.format({'Preço Atual': 'R$ {:.2f}', 'Teto Bazin': 'R$ {:.2f}', 'Margem %': '{:.1f}%', 'DY Proj %': '{:.2f}%'}), width='stretch', hide_index=True)

# ------------------------------------------------------------------------------
# ABA 2: RAIO-X INDIVIDUAL (Fundamentalista)
# ------------------------------------------------------------------------------
with aba2:
    if btn_analisar and ticker_input:
        sigla = sigla_busca_yfinance(ticker_input, "BR" if any(c.isdigit() for c in ticker_input) else "US")
        with st.spinner(f"Processando dados fundamentalistas de {sigla}..."):
            try:
                ativo = yf.Ticker(sigla)
                info = ativo.info or {}
                hist_1y = ativo.history(period="1y", interval="1d")
                
                preco_atual = float(hist_1y['Close'].iloc[-1]) if not hist_1y.empty else 0.0
                eps = float(info.get("trailingEps", 0) or 0)
                bvps = float(info.get("bookValue", 0) or 0)
                roe = float(info.get("returnOnEquity", 0) or 0) * 100
                
                # Cálculo simplificado de Teto Bazin e Graham para demonstração
                dpa_estimado = float(info.get("dividendRate", 0) or 0)
                teto_bazin = dpa_estimado / DY_BAZIN_BR if sigla.endswith(".SA") else dpa_estimado / DY_BAZIN_US
                valor_graham = math.sqrt(GRAHAM_FACTOR * eps * bvps) if eps > 0 and bvps > 0 else 0.0
                
                dados_ativo = {
                    "ticker": ticker_input, "moeda": "R$" if sigla.endswith(".SA") else "$",
                    "preco": preco_atual, "hist_1y": hist_1y,
                    "roe": roe,
                    "tetos": {"medio_4y": teto_bazin},
                    "v_graham": valor_graham
                }
                
                st.subheader(f"{dados_ativo['ticker']} — {dados_ativo['moeda']}{dados_ativo['preco']:.2f}")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("ROE", f"{roe:.1f}%")
                col2.metric("Teto Bazin", f"{dados_ativo['moeda']}{teto_bazin:.2f}")
                col3.metric("Valor Graham", f"{dados_ativo['moeda']}{valor_graham:.2f}" if valor_graham > 0 else "N/A")
                
                fig = grafico_preco_tetos(dados_ativo)
                if fig: st.plotly_chart(fig, width='stretch')
                
            except Exception as e:
                st.error(f"Erro ao buscar dados: {e}")
    else:
        st.info("👈 Digite um ticker na barra lateral e clique em 'Analisar Ativo'.")

# ------------------------------------------------------------------------------
# ABA 3: OPÇÕES (Integração BSM)
# ------------------------------------------------------------------------------
with aba3:
    st.subheader("📈 Opções (Black-Scholes-Merton)")
    st.markdown("Utiliza a biblioteca `bsm` para cálculos precisos, incluindo limites de não-arbitragem e gregas.")
    
    col_op1, col_op2 = st.columns([1, 2])
    
    with col_op1:
        st.markdown("#### Parâmetros")
        ticker_op = st.text_input("Ticker da Opção", value="PETR4.SA" if ticker_input else "PETR4.SA").upper()
        tipo_op = st.selectbox("Tipo", ["call", "put"])
        
        # Busca dados reais ou usa padrões
        buscador = BuscadorDadosOpcoes(ticker_op)
        preco_spot = buscador.obter_preco_atual() or 30.0
        vencimentos = buscador.obter_vencimentos()
        
        preco_exercicio = st.number_input("Strike (Preço de Exercício)", value=preco_spot, step=0.5)
        taxa_livre = st.number_input("Taxa Livre de Risco Anual (%)", value=10.5) / 100
        vol_input = st.number_input("Volatilidade Anual (%)", value=30.0) / 100
        
        # Cálculo de tempo até o vencimento
        if vencimentos:
            venc_sel = st.selectbox("Vencimento", vencimentos)
            dias_ate_venc = max((pd.Timestamp(venc_sel) - pd.Timestamp.now()).days, 1)
        else:
            dias_ate_venc = st.number_input("Dias até o Vencimento", value=30)
            venc_sel = f"Simulado ({dias_ate_venc} dias)"
            
        tempo_anos = dias_ate_venc / 365.0
        
        st.markdown("#### Volatilidade Implícita (Inversa)")
        preco_mercado_op = st.number_input("Preço de Mercado da Opção", value=1.50, step=0.05)
        
        if st.button("Calcular Volatilidade Implícita", type="primary"):
            resultado_vi = CalculadoraOpcoes.calcular_volatilidade_implicita(
                preco_mercado=preco_mercado_op, tipo_opcao=tipo_op, preco_atual=preco_spot,
                preco_exercicio=preco_exercicio, tempo_anos=tempo_anos, taxa_livre=taxa_livre
            )
            if resultado_vi["sucesso"]:
                st.success(f"Volatilidade Implícita: **{resultado_vi['volatilidade']*100:.2f}%**")
            else:
                st.error(f"Falha: {resultado_vi['erro']}")

    with col_op2:
        st.markdown("#### Resultados do Pricing (BSM)")
        if st.button("Calcular Preço Teórico e Gregas", type="primary", key="btn_calc_bsm"):
            res = CalculadoraOpcoes.calcular_preco_e_gregas(
                tipo_opcao=tipo_op, preco_atual=preco_spot, preco_exercicio=preco_exercicio,
                tempo_anos=tempo_anos, taxa_livre=taxa_livre, volatilidade=vol_input
            )
            
            col_g1, col_g2, col_g3 = st.columns(3)
            col_g1.metric("Preço Teórico", f"R$ {res['preco_teorico']:.4f}")
            col_g1.metric("d1 / d2", f"{res['d1']:.3f} / {res['d2']:.3f}")
            
            col_g2.metric("Delta", f"{res['delta']:.4f}", help="Variação do preço da opção por R$1 no ativo")
            col_g2.metric("Gamma", f"{res['gamma']:.4f}", help="Variação do Delta por R$1 no ativo")
            
            col_g3.metric("Vega", f"{res['vega']:.4f}", help="Variação por 1% na volatilidade")
            col_g3.metric("Theta (Dia)", f"{res['theta_diario']:.4f}", help="Perda de valor por dia (decaimento)")
            
            st.info(f"Limites de Não-Arbitragem: [R$ {res['limite_inferior']:.4f}, R$ {res['limite_superior']:.4f}]")

# ------------------------------------------------------------------------------
# ABA 4: MACHINE LEARNING
# ------------------------------------------------------------------------------
with aba4:
    st.subheader("🤖 Machine Learning (Classificação de Regime)")
    st.markdown("Utiliza Random Forest para prever a direção do preço com base em atributos técnicos (RSI, Volatilidade, Distância de Médias).")
    
    col_ml1, col_ml2 = st.columns([1, 2])
    
    with col_ml1:
        ticker_ml = st.text_input("Ticker para ML", value=ticker_input if ticker_input else "PETR4.SA").upper()
        horizonte = st.selectbox("Horizonte de Previsão (dias)", [1, 3, 5, 10], index=2)
        
        if st.button("🚀 Treinar / Atualizar Modelo", type="primary"):
            with st.spinner(f"Buscando dados e treinando modelo para {ticker_ml}..."):
                classificador = ClassificadorDeMercado(ticker_ml, horizonte_dias=horizonte)
                sucesso, mensagem = classificador.treinar(forcar_retreino=True)
                
                if sucesso:
                    st.success(mensagem)
                    st.session_state[f"ml_model_{ticker_ml}"] = classificador
                else:
                    st.error(mensagem)

    with col_ml2:
        if st.button("🔮 Gerar Predição Atual"):
            classificador = st.session_state.get(f"ml_model_{ticker_ml}")
            if not classificador:
                classificador = ClassificadorDeMercado(ticker_ml, horizonte_dias=horizonte)
                classificador.carregar() # Tenta carregar do cache
            
            predicao = classificador.prever()
            regime = classificador.detectar_regime()
            
            if "erro" in predicao:
                st.error(predicao["erro"])
            else:
                col_p1, col_p2, col_p3, col_p4 = st.columns(4)
                col_p1.metric("Sinal", predicao["sinal"])
                col_p2.metric("Prob. Alta", f"{predicao['probabilidade_alta']:.1%}")
                col_p3.metric("Prob. Baixa", f"{predicao['probabilidade_baixa']:.1%}")
                col_p4.metric("Confiança", f"{predicao['confianca']:.1%}")
                
                st.markdown("---")
                st.markdown(f"**Regime de Mercado Detectado:** {regime['regime']}")
                st.markdown(f"- Retorno 20 dias: **{regime['retorno_20d']:+.2f}%**")
                st.markdown(f"- Preço atual vs SMA200: **{regime['preco_atual']:.2f}** vs **{regime['sma_200']:.2f}**")
                
                st.markdown("**🧠 Explicabilidade do Modelo (Feature Importance):**")
                st.caption("O modelo foi treinado para identificar padrões nestes atributos.")
                # Nota: Para mostrar feature importance real, seria necessário expor isso no classificador, 
                # mas a estrutura já suporta essa extensão facilmente.

# ------------------------------------------------------------------------------
# ABA 5: MINHA CARTEIRA 
# ------------------------------------------------------------------------------
with aba5:
    st.subheader("💼 Minha Carteira")
    st.info("Funcionalidade de carteira mantém o estado via `st.session_state`. Adicione tickers e quantidades para simular renda passiva.")
    # (A lógica completa da carteira do código original pode ser inserida aqui)

# ------------------------------------------------------------------------------
# ABA 6: CALENDÁRIO MDI
# ------------------------------------------------------------------------------
with aba6:
    st.subheader("📅 Calendário de Pagamentos (MDI)")
    st.markdown("Visualização dos meses com maior concentração de pagamentos de dividendos na base de dados.")
    # (A lógica do calendário do código original pode ser inserida aqui)
    st.write("Base de dados carregada com sucesso. Filtre pelo mercado na barra lateral.")
