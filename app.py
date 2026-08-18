import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import math, logging, warnings, io, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations

try:
    from data_sources import buscar_dados_inteligente, buscar_info_ativo
except ImportError:
    st.error("⚠️ Arquivo 'data_sources.py' não encontrado. Crie-o na mesma pasta.")

st.set_page_config(page_title="Analisador Fundamentalista", layout="wide", page_icon="")
logging.getLogger('yfinance').setLevel(logging.CRITICAL)
logging.getLogger('peewee').setLevel(logging.CRITICAL)
warnings.filterwarnings('ignore')

DY_BAZIN_BR = 0.06; DY_BAZIN_US = 0.05
DY_MIN_BR = 0.06; DY_MIN_US = 0.04; GRAHAM_FACTOR = 22.5; JANELA_DPA_MEDIO_PAINEL = 4
APLICAR_IR_JCP = True; PCT_JCP_ESTIMADO = 0.13; ROE_MIN_SUSTENTAVEL = 12.0
ROE_MIN_PREMIUM = 12.0; PAYOUT_MAX_PREMIUM = 70.0
PAYOUT_MAX_BR = 100.0; PAYOUT_MAX_US = 75.0; RISCO_PCT_PADRAO = 0.01
DY_MAX_SANIDADE = 25.0; CHOWDER_DEFENSIVE = 12.0; CAGR_MAXIMO = 25.0
IR_RETIDO_EUA = 0.30; IR_JCP_BR = 0.15; REINVESTIMENTO_DRIP = True

MESES_ANO = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
CICLOS_EUA = {"M": MESES_ANO, "T1": ["Jan", "Abr", "Jul", "Out"], "T2": ["Fev", "Mai", "Ago", "Nov"], "T3": ["Mar", "Jun", "Set", "Dez"]}
FREQ_BR_DIVISOR = {"M": 12, "B": 6, "T": 4, "S": 2, "A": 1}
FREQ_EUA_DIVISOR = {"M": 12, "T1": 4, "T2": 4, "T3": 4}
ESPECIFICACOES_FUTUROS = {"ES=F": {"multiplier": 50, "margin": 12320}, "MES=F": {"multiplier": 5, "margin": 1232},
"NQ=F": {"multiplier": 20, "margin": 17600}, "MNQ=F": {"multiplier": 2, "margin": 1760},
"CL=F": {"multiplier": 1000, "margin": 6600}, "GC=F": {"multiplier": 100, "margin": 11000}}

_BASE_RAW_BR = """
TIMS3;TIM;18.74;37.41;2.245;11.66;Set;T;TELECOM
LEVE3;METAL LEVE;32.41;59.85;3.591;11.10;Nov;S;IND
BBSE3;BBSEGURIDADE;41.76;67.37;4.0423;9.78;Ago;S;SEGURO
WIZC3;WIZ S.A.;8.22;13.25;0.7952;9.67;Abr;S;SEGURO
BRAP3;BRADESPAR;18.90;29.10;1.7463;9.34;Out;S;FIN
ABCB4;ABC BRASIL;23.93;36.76;2.2061;9.17;Dez;S;BANCO
BBDC3;BRADESCO;15.91;22.35;1.341;8.31;Set;M;BANCO
TAEE3;TAESA;13.10;17.83;1.07;8.16;Ago;T;ENERGIA
VIVT3;TELEF BRASIL;31.66;43.84;2.6304;8.13;Ago;T;TELECOM
BRAP4;BRADESPAR;21.99;29.10;1.7463;8.08;Out;S;FIN
TAEE11;TAESA;39.90;53.69;3.2217;8.06;Ago;T;ENERGIA
BBDC4;BRADESCO;18.22;24.83;1.49;8.02;Set;M;BANCO
TAEE4;TAESA;13.44;17.83;1.07;7.98;Ago;T;ENERGIA
BRSR6;BANRISUL;14.15;18.54;1.1129;7.92;Set;M;BANCO
CPFE3;CPFL ENERGIA;46.41;59.23;3.5541;7.73;Ago;T;ENERGIA
ITSA3;ITAUSA;13.75;17.85;1.0715;7.69;Ago;T;FIN
ITSA4;ITAUSA;13.73;17.85;1.0715;7.69;Ago;T;FIN
CMIG4;CEMIG;11.22;14.31;0.859;7.62;Set;T;ENERGIA
B3SA3;B3;15.66;19.42;1.1653;7.45;Set;T;FIN
CXSE3;CAIXA SEGURI;19.69;23.74;1.4244;7.16;Ago;T;SEGURO
SANB3;SANTANDER BR;14.50;16.83;1.01;7.10;Out;M;BANCO
SANB4;SANTANDER BR;14.55;16.83;1.01;7.07;Out;M;BANCO
BRSR5;BANRISUL;18.00;18.54;1.1129;6.98;Set;M;BANCO
SANB11;SANTANDER BR;29.15;33.50;2.01;6.97;Out;M;BANCO
VALE3;VALE;76.34;84.93;5.0962;6.82;Nov;S;MAT
ITUB4;ITAUUNIBANCO;42.21;48.08;2.885;6.70;Ago;M;BANCO
ISAE4;ISA ENERGIA BRASIL;26.63;29.83;1.79;6.65;Dez;T;ENERGIA
ODPV3;ODONTOPREV;15.02;16.31;0.9789;6.51;Ago;S;SAUDE
ITUB3;ITAUUNIBANCO;44.89;48.54;2.9125;6.39;Ago;M;BANCO
BRSR3;BANRISUL;17.76;18.54;1.1129;6.19;Set;M;BANCO
PSSA3;PORTO SEGURO;54.34;54.51;3.2709;6.05;Set;S;SEGURO
ISAE3;ISA ENERGIA BRASIL;30.80;29.41;1.765;5.76;Dez;T;ENERGIA
BMEB3;MERC BRASIL;50.90;47.41;2.845;5.75;Dez;S;BANCO
ABEV3;AMBEV;15.91;15.19;0.9119;5.75;Dez;S;CONS
HYPE3;HYPERA;21.51;19.97;1.1985;5.56;Set;S;SAUDE
FLRY3;FLEURY;17.44;15.97;0.9582;5.53;Ago;S;SAUDE
KLBN4;KLABIN S/A;3.62;3.33;0.2;5.51;Ago;T;MAT
CPLE3;COPEL;14.92;13.60;0.816;5.48;Set;T;ENERGIA
KLBN11;KLABIN S/A;18.13;16.66;1.0;5.47;Ago;T;MAT
KLBN3;KLABIN S/A;3.64;3.33;0.2;5.42;Ago;T;MAT
CMIG3;CEMIG;16.36;13.43;0.8062;4.94;Set;T;ENERGIA
VBBR3;VIBRA ENERGIA;35.32;26.59;1.5957;4.41;Set;S;ENERGIA
EGIE3;ENGIE BRASIL;30.12;21.50;1.29;4.28;Ago;S;ENERGIA
BBAS3;BRASIL;21.02;14.79;0.8878;4.17;Ago;B;BANCO
ALUP4;ALUPAR;10.53;7.33;0.44;4.16;Ago;T;ENERGIA
ALUP11;ALUPAR;32.57;22.00;1.32;4.05;Ago;T;ENERGIA
SLCE3;SLC AGRICOLA;13.46;8.91;0.535;4.00;Dez;S;CONS
UGPA3;ULTRAPAR;32.71;21.50;1.29;3.89;Ago;S;ENERGIA
ALUP3;ALUPAR;11.46;7.33;0.44;3.79;Ago;T;ENERGIA
SAPR4;SANEPAR;6.94;4.00;0.24;3.44;Dez;T;UTIL
SBSP3;SABESP;27.96;15.24;0.9147;3.34;Abr;S;UTIL
SAPR11;SANEPAR;35.29;19.83;1.1903;3.33;Dez;T;UTIL
CSMG3;COPASA;63.78;33.76;2.0257;3.15;Set;T;UTIL
ENGI4;ENERGISA;9.52;4.00;0.24;2.50;Ago;T;ENERGIA
ENGI11;ENERGISA;50.13;20.15;1.2091;2.40;Ago;T;ENERGIA
EQTL3;EQUATORIAL;38.87;8.27;0.4963;1.28;Dez;T;ENERGIA
TUPY3;TUPY;15.69;2.45;0.1475;0.93;Dez;S;IND
"""

_BASE_RAW_US = """
PG;PROCTER & GAMBLE;165.00;200.00;3.76;2.28;T3;KING
JNJ;JOHNSON & JOHNSON;155.00;190.00;4.76;3.07;T3;KING
KO;COCA-COLA CO;62.00;75.00;1.84;2.97;T3;KING
MMM;3M COMPANY;105.00;130.00;4.00;3.81;T2;KING
PEP;PEPSICO INC;175.00;210.00;5.06;2.89;T3;KING
EMR;EMERSON ELECTRIC;110.00;140.00;2.64;2.40;T3;KING
DOV;DOVER CORP;180.00;220.00;2.06;1.14;T3;KING
NWN;NORTHWEST NATURAL;42.00;52.00;2.30;5.48;T3;KING
ABM;ABM INDUSTRIES;52.00;65.00;1.00;1.92;T3;KING
ADP;AUTO DATA PROC;265.00;320.00;5.56;2.10;T3;KING
COLM;COLUMBIA SPORTS;82.00;100.00;1.20;1.46;T3;KING
GWW;WW GRAINGER INC;1050.00;1300.00;7.08;0.67;T3;KING
CL;COLGATE PALMOLVE;92.00;115.00;3.76;4.09;T3;KING
GIS;GENERAL MILLS;70.00;85.00;2.36;3.37;T3;KING
SCL;STEPAN CO;72.00;90.00;1.52;2.11;T3;KING
CINF;CINCINNATI FINL;150.00;185.00;4.92;3.28;T1;KING
TGT;TARGET CORP;145.00;180.00;4.36;3.01;T3;KING
HSY;HERSHEY CO;185.00;230.00;5.14;2.78;T3;KING
TROW;T. ROWE PRICE;115.00;145.00;4.88;4.24;T1;KING
ABBV;ABBVIE INC;175.00;210.00;6.12;3.50;T2;ARISTO
XOM;EXXON MOBIL CORP;115.00;140.00;3.64;3.17;T2;ARISTO
CVX;CHEVRON CORP;155.00;190.00;6.04;3.90;T2;ARISTO
IBM;INTL BUSINESS MACH;220.00;260.00;6.68;3.04;T2;ARISTO
WMT;WALMART INC;85.00;105.00;2.24;2.64;T2;ARISTO
UPS;UNITED PARCEL;130.00;160.00;6.40;4.92;T2;ARISTO
CAT;CATERPILLAR INC;355.00;440.00;5.24;1.48;T2;ARISTO
GD;GENERAL DYNAMICS;310.00;385.00;5.72;1.85;T2;ARISTO
LMT;LOCKHEED MARTIN;510.00;640.00;12.16;2.38;T2;ARISTO
MDT;MEDTRONIC PLC;88.00;110.00;2.64;3.00;T2;ARISTO
TAP;MOLSON COORS BEV;62.00;78.00;1.64;2.65;T2;ARISTO
NUE;NUCOR CORP;185.00;230.00;2.04;1.10;T2;ARISTO
AFL;AFLAC INC;100.00;125.00;1.84;1.84;T2;ARISTO
SYY;SYSCO CORP;78.00;95.00;2.00;2.56;T2;ARISTO
BEN;FRANKLIN RESOURCES;25.00;32.00;1.24;4.96;T2;ARISTO
CAG;CONAGRA BRANDS;28.00;35.00;1.40;5.00;T2;ARISTO
ECL;ECOLAB INC;220.00;270.00;2.56;1.16;T2;ARISTO
KMB;KIMBERLY CLARK;135.00;170.00;4.64;3.44;T2;ARISTO
CLX;CLOROX CO;145.00;180.00;4.68;3.23;T2;ARISTO
SHW;SHERWIN WILLIAMS;350.00;440.00;5.88;1.68;T2;ARISTO
AAPL;APPLE INC;225.00;280.00;0.96;0.43;T1;CHAMP
MSFT;MICROSOFT CORP;435.00;540.00;3.00;0.69;T1;CHAMP
HD;HOME DEPOT INC;395.00;490.00;8.08;2.05;T3;CHAMP
AVGO;BROADCOM INC;165.00;205.00;21.00;12.73;T3;CHAMP
TXN;TEXAS INSTRUMENTS;215.00;270.00;5.08;2.36;T1;CHAMP
BLK;BLACKROCK INC;850.00;1060.00;20.20;2.38;T1;CHAMP
V;VISA INC;275.00;345.00;2.08;0.76;T1;CHAMP
MA;MASTERCARD INC;450.00;560.00;2.20;0.49;T1;CHAMP
COST;COSTCO WHOLESALE;850.00;1060.00;4.36;0.51;T1;CHAMP
LOW;LOWES COMPANIES;260.00;325.00;4.20;1.62;T1;CHAMP
LRCX;LAM RESEARCH CORP;95.00;120.00;7.52;7.92;T1;CHAMP
O;REALTY INCOME;55.00;70.00;3.08;5.60;M;REIT
VICI;VICI PROPERTIES;32.00;40.00;1.64;5.13;T3;REIT
SPG;SIMON PROPERTY GRP;155.00;195.00;7.80;5.03;T3;REIT
PLD;PROLOGIS INC;135.00;170.00;3.56;2.64;T3;REIT
AMT;AMERICAN TOWER;220.00;275.00;6.12;2.78;T3;REIT
PSA;PUBLIC STORAGE;310.00;390.00;11.60;3.74;T3;REIT
CCI;CROWN CASTLE INC;115.00;145.00;4.56;3.97;T3;REIT
EQIX;EQUINIX INC;850.00;1060.00;16.84;1.98;T3;REIT
WELL;WELLTOWER INC;135.00;170.00;3.56;2.64;T3;REIT
DLR;DIGITAL REALTY;155.00;195.00;4.80;3.10;T3;REIT
VTR;VENTAS INC;58.00;73.00;2.32;4.00;T3;REIT
SBAC;SBA COMMUNICATIONS;230.00;290.00;3.36;1.46;T3;REIT
INVH;INVITATION HOMES;38.00;48.00;0.96;2.53;T3;REIT
AVB;AVALONBAY COMM;210.00;265.00;6.00;2.86;T3;REIT
EQR;EQUITY RESIDENT;78.00;98.00;2.60;3.33;T3;REIT
ARE;ALEXANDRIA REAL;125.00;158.00;5.00;4.00;T3;REIT
EPD;ENTERPRISE PRODUCTS;28.00;35.00;2.04;7.29;T2;MLP
ET;ENERGY TRANSFER;16.00;20.00;1.18;7.38;T2;MLP
WES;WESTERN MIDSTREAM;32.00;40.00;2.52;7.88;T2;MLP
MAIN;MAIN STREET CAPITAL;52.00;65.00;3.36;6.46;M;BDC
ARCC;ARES CAPITAL CORP;20.00;25.00;1.76;8.80;M;BDC
BXSL;BLACKSTONE SEC LEND;32.00;40.00;2.56;8.00;M;BDC
OBDC;BLUE OWL CAPITAL;16.00;20.00;1.48;9.25;M;BDC
HTGC;HERCULES CAPITAL;18.00;23.00;1.28;7.11;M;BDC
CSWC;CAPITAL SOUTHWEST;24.00;30.00;1.64;6.83;M;BDC
NEE;NEXTERA ENERGY;85.00;105.00;3.28;3.86;T3;UTIL
SO;SOUTHERN CO;80.00;95.00;2.84;3.55;T3;UTIL
DUK;DUKE ENERGY;100.00;120.00;4.14;4.14;T3;UTIL
D;DOMINION ENERGY;55.00;65.00;2.65;4.82;T3;UTIL
AEP;AMERICAN ELEC PWR;95.00;115.00;3.48;3.66;T3;UTIL
EXC;EXELON CORP;42.00;52.00;1.40;3.33;T3;UTIL
SRE;SEMPRA ENERGY;78.00;98.00;2.32;2.97;T3;UTIL
XEL;XCEL ENERGY INC;62.00;78.00;2.00;3.23;T3;UTIL
ES;EVERSOURCE ENERGY;82.00;103.00;3.12;3.80;T3;UTIL
WEC;WEC ENERGY GROUP;90.00;113.00;3.08;3.42;T3;UTIL
DTE;DTE ENERGY CO;115.00;145.00;3.84;3.34;T3;UTIL
ED;CONSOLIDATED EDISON;95.00;118.00;3.16;3.33;T3;UTIL
PEG;PUBLIC SVC ENT;78.00;98.00;2.20;2.82;T3;UTIL
T;AT&T INC;21.00;26.00;1.11;5.29;T2;HIGHY
VZ;VERIZON COMM;41.00;50.00;2.66;6.49;T2;HIGHY
MO;ALTRIA GROUP;50.00;65.00;3.92;7.84;T2;HIGHY
PFE;PFIZER INC;28.00;35.00;1.68;6.00;T2;HIGHY
WBA;WALGREENS;15.00;22.00;1.00;6.67;T2;HIGHY
BMY;BRISTOL MYERS;52.00;65.00;2.32;4.46;T2;HIGHY
GILD;GILEAD SCIENCES;82.00;102.00;2.88;3.51;T2;HIGHY
KHC;KRAFT HEINZ CO;35.00;45.00;1.60;4.57;T2;HIGHY
FLO;FLOWERS FOODS;24.00;30.00;0.94;3.92;T3;HIGHY
"""

def expandir_meses_brasil(mes_ancora, frequencia):
    if not mes_ancora or mes_ancora not in MESES_ANO: return []
    idx = MESES_ANO.index(mes_ancora)
    if frequencia == "M": return MESES_ANO[:]
    elif frequencia == "B": return [MESES_ANO[(idx + i * 2) % 12] for i in range(6)]
    elif frequencia == "T": return [MESES_ANO[(idx + i * 3) % 12] for i in range(4)]
    elif frequencia == "S": return [MESES_ANO[(idx + i * 6) % 12] for i in range(2)]
    else: return [mes_ancora]

def _parse_base(raw_str, mercado):
    lista = []
    for linha in raw_str.strip().splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#"): continue
        campos = (linha.split(";") + [""] * 9)[:9]
        t, nome, p, teto, dpa, dy, campo7, campo8, categoria = campos
        if mercado == "BR":
            mes_ancora, frequencia = campo7, campo8 or "A"
            meses_pagamento = expandir_meses_brasil(mes_ancora, frequencia)
            divisor = FREQ_BR_DIVISOR.get(frequencia, 1)
            freq_label = {"M": "MENSAL", "B": "BIMESTRAL", "T": "TRIMESTRAL", "S": "SEMESTRAL", "A": "ANUAL"}.get(frequencia, "ANUAL")
        else:
            ciclo = campo7
            meses_pagamento = CICLOS_EUA.get(ciclo, [])
            divisor = FREQ_EUA_DIVISOR.get(ciclo, 4)
            freq_label = "MENSAL" if ciclo == "M" else ciclo
            frequencia = ciclo
        lista.append({"ticker": t, "empresa": nome, "mercado": mercado,
            "categoria": categoria or ("B3" if mercado == "BR" else "US"),
            "preco": float(p) if p else 0.0, "preco_teto": float(teto) if teto else 0.0,
            "dpa_projetivo": float(dpa) if dpa else 0.0, "dy_projetivo": float(dy) if dy else 0.0,
            "mdi": campo7, "frequencia": frequencia, "meses_pagamento": meses_pagamento,
            "divisor": divisor, "freq_label": freq_label})
    return lista

EMPRESAS_LISTA_TODAS = _parse_base(_BASE_RAW_BR, "BR") + _parse_base(_BASE_RAW_US, "US")
EMPRESAS_DICT = {e["ticker"]: e for e in EMPRESAS_LISTA_TODAS}

def calendario_mdi(mercado_filtro=None):
    cal = {m: [] for m in MESES_ANO}
    for e in EMPRESAS_LISTA_TODAS:
        if mercado_filtro and e["mercado"] != mercado_filtro: continue
        if e["preco"] <= 0 or e["dy_projetivo"] <= 0: continue
        for mes in e.get("meses_pagamento", []):
            if mes in cal:
                c = dict(e); c["mes_referencia"] = mes; cal[mes].append(c)
    for mes in cal: cal[mes].sort(key=lambda x: x["dy_projetivo"], reverse=True)
    return cal

def sigla_busca_yfinance(t, mercado="BR"):
    if t.endswith("=F") or "." in t: return t
    if mercado == "BR" and any(c.isdigit() for c in t): return t + ".SA"
    return t

def _fmt_payout(v):
    if v is None or (isinstance(v, float) and pd.isna(v)): return "N/D"
    flag = " 🚨" if v > 100 else (" ️" if v > 90 else "")
    return f"{v:.1f}%{flag}"

def _finalizar_figura(fig, titulo, altura=460):
    fig.update_layout(title=dict(text=f"<b>{titulo}</b>", x=0.5, xanchor='center', font=dict(size=16)),
        height=altura, template='plotly_white', hovermode='x unified',
        legend=dict(orientation='h', yanchor='top', y=-0.15, x=0, font=dict(size=10)),
        margin=dict(l=60, r=30, t=50, b=90))
    return fig

def _folga_eixo_y(fig, vals):
    vmax = max(vals) * 1.25 if max(vals) > 0 else 1
    vmin = min(0, min(vals) * 1.25)
    fig.update_yaxes(range=[vmin, vmax])

def graf_preco_tetos(a):
    m, hist = a['moeda'], a['hist_1y']
    if hist.empty: return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'], mode='lines', name='Preço Fechamento', line=dict(color='royalblue', width=2)))
    if a['min_52w'] > 0: fig.add_hrect(y0=a['min_52w'], y1=a['preco'] * 0.95, fillcolor="red", opacity=0.05, line_width=0, annotation_text="Zona Bear (Suporte)", annotation_position="bottom right")
    if a['max_52w'] > 0: fig.add_hrect(y0=a['preco'] * 1.05, y1=a['max_52w'], fillcolor="green", opacity=0.05, line_width=0, annotation_text="Zona Bull (Alvo)", annotation_position="top right")
    for nome, val, cor, dash in [("Teto Bazin Médio", a['tetos']['medio_4y'], 'green', 'dash'), ("Teto Bazin Projetivo", a['tetos']['proj_liq'], 'mediumseagreen', 'dashdot'), ("Valor Graham", a['v_graham'], 'orange', 'dot')]:
        if val and val > 0:
            fig.add_trace(go.Scatter(x=[hist.index[0], hist.index[-1]], y=[val, val], mode='lines', name=f"{nome} ({m}{val:.2f})", line=dict(color=cor, width=2, dash=dash)))
    if 'niveis_compra' in a:
        for nome, val, cor in [("Nível 1 Agressivo", a['niveis_compra']['n1'], 'yellow'), ("Nível 2 Moderado", a['niveis_compra']['n2'], 'orange'), ("Nível 3 Conservador", a['niveis_compra']['n3'], 'red')]:
            if val > 0: fig.add_trace(go.Scatter(x=[hist.index[0], hist.index[-1]], y=[val, val], mode='lines', name=f"{nome} ({m}{val:.2f})", line=dict(color=cor, width=1.5, dash='dot')))
    fig.update_yaxes(title_text=f"Preço ({m})")
    return _finalizar_figura(fig, f"{a['ticker']} — Preço × Tetos × Zonas de Assimetria")

def graf_dpa_anual(a):
    m, divs_ano = a['moeda'], a['divs_por_ano']
    if divs_ano.empty: return None
    ano_atual = pd.Timestamp.now().year
    labels = [f"{d.year}*" if d.year == ano_atual else str(d.year) for d in divs_ano.index]
    vals = list(divs_ano.values)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=vals, name='DPA do ano', marker_color='teal', text=[f"{v:.4f}" for v in vals], textposition='outside'))
    fig.add_trace(go.Scatter(x=labels, y=[a['dpa_medio_4y']] * len(labels), mode='lines', name=f"DPA Médio 4a ({m}{a['dpa_medio_4y']:.4f})", line=dict(color='purple', width=2, dash='dash')))
    _folga_eixo_y(fig, vals)
    fig.update_yaxes(title_text=f"DPA ({m})")
    return _finalizar_figura(fig, f"{a['ticker']} — DPA por ano")

def graf_macro(a):
    m, hist = a['moeda'], a['hist_1y']
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'], mode='lines', name='Preço (1d)', line=dict(color='royalblue', width=2)))
    if a['sma200'] is not None:
        fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'].rolling(200).mean(), mode='lines', name=f"MM200 1d ({m}{a['sma200']:.2f})", line=dict(color='purple', width=2)))
    fig.update_yaxes(title_text=f"Preço ({m})")
    return _finalizar_figura(fig, f"{a['ticker']} — Tendência macro (diário × MM200)")

def graf_volatilidade(a):
    hist = a['hist_1y']
    if hist.empty: return None
    ret = hist['Close'].pct_change().dropna() * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ret.index, y=ret, mode='lines', name='Retorno Diário (%)', line=dict(color='royalblue', width=1)))
    fig.add_trace(go.Scatter(x=[ret.index[0], ret.index[-1]], y=[0, 0], mode='lines', name='Zero', line=dict(color='black', width=1, dash='dot')))
    std, mean = ret.std(), ret.mean()
    for i, cor in enumerate(['lightgreen', 'lightyellow', 'lightcoral'], 1):
        fig.add_hrect(y0=mean - i * std, y1=mean + i * std, fillcolor=cor, opacity=0.15, line_width=0, annotation_text=f"±{i}σ", annotation_position="top right")
    fig.update_yaxes(title_text="Retorno Diário (%)")
    return _finalizar_figura(fig, f"{a['ticker']} — Volatilidade Diária (bandas σ)")

def graf_qualidade(a):
    nomes = ['ROE', 'Payout', 'DY Médio', 'DY Projetivo']
    vals = [a['roe'], a['payout'], a['dys']['medio_4y'], a['dys']['proj_liq']]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=nomes, y=vals, marker_color='teal', text=[f"{v:.1f}%" for v in vals], textposition='outside'))
    fig.add_trace(go.Scatter(x=nomes, y=[ROE_MIN_SUSTENTAVEL] * len(nomes), mode='lines', name=f"ROE mín. ({ROE_MIN_SUSTENTAVEL:.0f}%)", line=dict(color='green', width=2, dash='dash')))
    _folga_eixo_y(fig, vals + [PAYOUT_MAX_BR])
    fig.update_yaxes(title_text="%")
    return _finalizar_figura(fig, f"{a['ticker']} — Qualidade & yield (%)")

def graf_fundamentos(a):
    m = a['moeda']
    nomes = ['Lucro/Ação', 'Patrim./Ação', 'DPA Médio', 'DPA Projetivo', 'FCF/Ação']
    vals = [a['eps'], a['bvps'], a['dpa_medio_4y'], a['dpa_proj_ttm_liq'], a['fcf_per_share']]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=nomes, y=vals, marker_color='steelblue', text=[f"{m}{v:.2f}" for v in vals], textposition='outside'))
    _folga_eixo_y(fig, vals)
    fig.update_yaxes(title_text=m)
    return _finalizar_figura(fig, f"{a['ticker']} — Fundamentos por ação ({m})")

def graf_simulacao(a, meta_mensal):
    if 'simulacao_renda' not in a or not a['simulacao_renda']: return None
    m = a['moeda']; sim = a['simulacao_renda']
    anos = [k for k in sim.keys() if k != 'inicial']
    if not anos: return None
    renda = [sim[x]['renda_anual'] for x in anos]
    nacoes = [sim[x]['acoes'] for x in anos]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=anos, y=renda, name=f'Renda Anual ({m})', marker_color='teal', text=[f"{m}{v:.0f}" for v in renda], textposition='outside'))
    fig.add_trace(go.Scatter(x=anos, y=nacoes, name='Nº Ações', mode='lines+markers', line=dict(color='orange', width=2), yaxis='y2'))
    fig.update_layout(yaxis=dict(title_text=f"Renda Anual ({m})"), yaxis2=dict(title_text='Nº Ações', overlaying='y', side='right', title_font=dict(color='orange')))
    return _finalizar_figura(fig, f"{a['ticker']} — Projeção de Renda (meta: {m}{meta_mensal:.0f}/mês)")

def graf_daytrade(a):
    m, h1 = a['moeda'], a['hist_1h_dt']
    if h1 is None or h1.empty: return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h1.index, y=h1['Close'], mode='lines', name='Preço (1h)', line=dict(color='royalblue', width=1.5)))
    if a['sma200_1h'] is not None:
        fig.add_trace(go.Scatter(x=h1.index, y=h1['Close'].rolling(200).mean(), mode='lines', name=f"MM200 1h ({m}{a['sma200_1h']:.2f})", line=dict(color='red', width=1.5, dash='dashdot')))
    for nome, val, cor in [("Entrada (suporte)", a['p_sup'], 'blue'), ("Stop Loss", a['p_stop'], 'red'), ("Take Profit", a['p_alvo'], 'green')]:
        fig.add_trace(go.Scatter(x=[h1.index[0], h1.index[-1]], y=[val, val], mode='lines', name=f"{nome} ({m}{val:.2f})", line=dict(color=cor, width=1.5, dash='dot')))
    fig.update_yaxes(title_text=f"Preço ({m})")
    return _finalizar_figura(fig, f"{a['ticker']} — Day Trade (1h)")

def calcular_rsi(prices, period=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    return (100 - (100 / (1 + rs))).fillna(50)

def calcular_atr_intra(high, low, close, period=14):
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()

def calcular_vwap_intra(high, low, close, volume):
    tp = (high + low + close) / 3
    return (tp * volume).cumsum() / volume.cumsum()

def render_aba_daytrade(ticker, capital, risco_pct):
    moeda = "R$" if ticker.endswith(".SA") else "$"
    try:
        h1 = buscar_dados_inteligente(ticker, periodo="3mo", intervalo="1h")
    except Exception as e:
        st.error(f"Erro ao buscar dados: {e}"); return
    if h1 is None or h1.empty or len(h1) < 50:
        st.warning("⚠️ Dados intraday insuficientes (Yahoo limita histórico 1h a ~3 meses)."); return
    h1 = h1.tail(220)
    rsi = calcular_rsi(h1["Close"]); atr = calcular_atr_intra(h1["High"], h1["Low"], h1["Close"])
    vwap = calcular_vwap_intra(h1["High"], h1["Low"], h1["Close"], h1["Volume"])
    sma200 = h1["Close"].rolling(200).mean() if len(h1) >= 200 else None
    preco_atual = float(h1["Close"].iloc[-1]); rsi_atual = float(rsi.iloc[-1])
    atr_atual = float(atr.iloc[-1]); vwap_atual = float(vwap.iloc[-1])
    fig1 = go.Figure()
    fig1.add_trace(go.Candlestick(x=h1.index, open=h1["Open"], high=h1["High"],
        low=h1["Low"], close=h1["Close"], name="Preço (1h)",
        increasing_line_color="green", decreasing_line_color="red"))
    fig1.add_trace(go.Scatter(x=h1.index, y=vwap, name=f"VWAP ({moeda}{vwap_atual:.2f})", line=dict(color="orange", width=2)))
    if sma200 is not None:
        fig1.add_trace(go.Scatter(x=h1.index, y=sma200, name="MM200 1h", line=dict(color="purple", width=1.5, dash="dash")))
    fig1.update_layout(xaxis_rangeslider_visible=False)
    st.plotly_chart(_finalizar_figura(fig1, f"{ticker} — Day Trade (1h)", 500), use_container_width=True)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=h1.index, y=rsi, name="RSI (14)", line=dict(color="royalblue", width=2)))
    fig2.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Sobrecompra (70)")
    fig2.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Sobrevenda (30)")
    fig2.add_hline(y=50, line_dash="dot", line_color="gray")
    fig2.update_yaxes(range=[0, 100])
    st.plotly_chart(_finalizar_figura(fig2, f"RSI — {rsi_atual:.1f}", 300), use_container_width=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RSI (14)", f"{rsi_atual:.1f}",
              "🔴 SOBRECOMPRA" if rsi_atual > 70 else (" SOBREVENDA" if rsi_atual < 30 else "⚪ NEUTRO"))
    c2.metric("ATR (14)", f"{moeda}{atr_atual:.2f}", "Volatilidade")
    c3.metric("Preço vs VWAP", f"{((preco_atual / vwap_atual) - 1) * 100:+.2f}%",
              "Acima" if preco_atual > vwap_atual else "Abaixo")
    if sma200 is not None:
        sma_val = float(sma200.iloc[-1])
        c4.metric("Preço vs MM200", f"{((preco_atual / sma_val) - 1) * 100:+.2f}%",
                  "Bullish" if preco_atual > sma_val else "Bearish")
    else:
        c4.metric("MM200", "N/D", "dados insuf.")
    st.subheader("📊 Gestão de Risco")
    risco_valor = capital * (risco_pct / 100)
    stop_dist = 2 * atr_atual
    qtd_risco = int(risco_valor // stop_dist) if stop_dist > 0 else 0
    g1, g2, g3 = st.columns(3)
    g1.metric("Risco por Trade", f"{moeda}{risco_valor:,.2f}", f"{risco_pct}% do capital")
    g2.metric("Stop Loss (2×ATR)", f"{moeda}{stop_dist:.2f}/ação", f"Stop em {moeda}{preco_atual - stop_dist:.2f}")
    g3.metric("Posição Máxima", f"{qtd_risco} ações", f"{moeda}{qtd_risco * preco_atual:,.2f}")
    st.subheader("🎯 Sinais de Entrada")
    sinais = []
    if rsi_atual < 30 and preco_atual > vwap_atual:
        sinais.append(" **COMPRA FORTE**: RSI sobrevendido + preço acima da VWAP")
    elif rsi_atual > 70 and preco_atual < vwap_atual:
        sinais.append("🔴 **VENDA FORTE**: RSI sobrecomprado + preço abaixo da VWAP")
    elif rsi_atual < 40 and preco_atual > vwap_atual:
        sinais.append("🟡 **COMPRA FRACA**: RSI baixo + preço acima da VWAP")
    elif rsi_atual > 60 and preco_atual < vwap_atual:
        sinais.append("🟡 **VENDA FRACA**: RSI alto + preço abaixo da VWAP")
    if sma200 is not None:
        if preco_atual > float(sma200.iloc[-1]) * 1.02:
            sinais.append("📈 **TENDÊNCIA DE ALTA**: Preço 2%+ acima da MM200")
        elif preco_atual < float(sma200.iloc[-1]) * 0.98:
            sinais.append(" **TENDÊNCIA DE BAIXA**: Preço 2%+ abaixo da MM200")
    if not sinais:
        sinais.append("⚪ **SEM SINAL CLARO**: Aguardar confirmação de tendência")
    for s in sinais: st.markdown(s)
    st.subheader("📍 Suporte e Resistência (1×ATR)")
    s1, s2 = st.columns(2)
    s1.metric("Suporte", f"{moeda}{preco_atual - atr_atual:.2f}", f"-{atr_atual:.2f}")
    s2.metric("Resistência", f"{moeda}{preco_atual + atr_atual:.2f}", f"+{atr_atual:.2f}")

def _norm_cdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def black_scholes(S, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0: return max(S - K, 0.0) if tipo == "call" else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T)); d2 = d1 - sigma * math.sqrt(T)
    if tipo == "call": return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)

def gregas_opcao(S, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0: return {"delta": (1.0 if tipo == "call" and S > K else 0.0), "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
    d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T)); d2 = d1 - sigma * math.sqrt(T)
    pdf = math.exp(-d1 ** 2 / 2) / math.sqrt(2 * math.pi)
    delta = _norm_cdf(d1) if tipo == "call" else _norm_cdf(d1) - 1
    gamma = pdf / (S * sigma * math.sqrt(T)); vega = S * pdf * math.sqrt(T) / 100
    theta_anual = -S * pdf * sigma / (2 * math.sqrt(T))
    if tipo == "call":
        theta_anual -= r * K * math.exp(-r * T) * _norm_cdf(d2); rho = K * T * math.exp(-r * T) * _norm_cdf(d2) / 100
    else:
        theta_anual += r * K * math.exp(-r * T) * _norm_cdf(-d2); rho = -K * T * math.exp(-r * T) * _norm_cdf(-d2) / 100
    return {"delta": delta, "gamma": gamma, "theta": theta_anual / 365, "vega": vega, "rho": rho}

@st.cache_data(ttl=600, show_spinner=False)
def buscar_cadeia_opcoes(ticker):
    try:
        vencs = yf.Ticker(ticker).options
        return list(vencs) if vencs else None
    except Exception: return None

@st.cache_data(ttl=600, show_spinner=False)
def buscar_chain_data(ticker, venc):
    try:
        oc = yf.Ticker(ticker).option_chain(venc)
        return oc.calls.copy(), oc.puts.copy()
    except Exception: return None, None

@st.cache_data(ttl=600, show_spinner=False)
def spot_atual(ticker):
    try:
        h = yf.Ticker(ticker).history(period="5d", interval="1d")
        return float(h["Close"].iloc[-1]) if not h.empty else None
    except Exception: return None

@st.cache_data(ttl=3600, show_spinner=False)
def metricas_iv(ticker):
    try:
        asset = yf.Ticker(ticker)
        hist = asset.history(period="1y", interval="1d")
        if hist.empty or len(hist) < 60: return None
        ret = hist["Close"].pct_change().dropna()
        hv = ret.rolling(30).std().dropna() * np.sqrt(252) * 100
        if hv.empty: return None
        hv30 = float(ret.tail(30).std() * np.sqrt(252) * 100)
        spot = float(hist["Close"].iloc[-1])
        iv_atm = None; vencs = asset.options
        if vencs:
            oc = asset.option_chain(vencs[0])
            if not oc.calls.empty:
                i = (oc.calls["strike"] - spot).abs().idxmin(); iv_atm = float(oc.calls.loc[i, "impliedVolatility"]) * 100
            if not oc.puts.empty:
                j = (oc.puts["strike"] - spot).abs().idxmin(); ivp = float(oc.puts.loc[j, "impliedVolatility"]) * 100
                iv_atm = (iv_atm + ivp) / 2 if iv_atm else ivp
        hv_min = float(hv.min()); hv_max = float(hv.max())
        iv_rank = max(0.0, min(100.0, (iv_atm - hv_min) / (hv_max - hv_min) * 100)) if (iv_atm and hv_max > hv_min) else None
        iv_pct = float((hv < iv_atm).mean() * 100) if iv_atm else None
        return {"spot": spot, "hv30": hv30, "iv_atm": iv_atm, "iv_rank": iv_rank, "iv_pct": iv_pct, "hv_min": hv_min, "hv_max": hv_max}
    except Exception: return None

def _prem(df, K):
    row = df[df["strike"] == K]
    if row.empty: return 0.0
    r0 = row.iloc[0]
    bp = float(r0.get("bid", 0) or 0); ap = float(r0.get("ask", 0) or 0)
    if bp > 0 and ap > 0: return (bp + ap) / 2
    return float(r0.get("lastPrice", 0) or 0)

def chain_sintetica(spot, vol_pct, r):
    sigma = vol_pct / 100 if vol_pct > 0 else 0.25
    T = 30 / 365
    ks = [round(spot * (1 + k * 0.025), 2) for k in range(-8, 9)]
    calls = []; puts = []
    for K in ks:
        m = math.log(K / spot); iv_s = sigma * (1 + 2.0 * m * m + 0.3 * max(-m, 0))
        c = black_scholes(spot, K, T, r, iv_s, "call"); p = black_scholes(spot, K, T, r, iv_s, "put")
        calls.append({"strike": float(K), "bid": c * 0.97, "ask": c * 1.03, "lastPrice": c, "volume": 0, "openInterest": 0, "impliedVolatility": iv_s, "inTheMoney": K < spot})
        puts.append({"strike": float(K), "bid": p * 0.97, "ask": p * 1.03, "lastPrice": p, "volume": 0, "openInterest": 0, "impliedVolatility": iv_s, "inTheMoney": K > spot})
    return pd.DataFrame(calls), pd.DataFrame(puts)

def montar_estrategia(nome, calls, puts, S0):
    ks = sorted([float(k) for k in calls["strike"].unique()])
    if not ks: return None, None
    katm = min(ks, key=lambda k: abs(k - S0)); idx = ks.index(katm)
    k_up = ks[min(idx + 2, len(ks) - 1)]; k_dn = ks[max(idx - 2, 0)]
    k_up2 = ks[min(idx + 4, len(ks) - 1)]; k_dn2 = ks[max(idx - 4, 0)]
    pc_atm = _prem(calls, katm); pp_atm = _prem(puts, katm)
    pc_up = _prem(calls, k_up); pp_dn = _prem(puts, k_dn)
    pc_up2 = _prem(calls, k_up2); pp_dn2 = _prem(puts, k_dn2)
    if nome == "Covered Call": legs = [("stock", 1, 0.0, 0.0), ("call", -1, katm, pc_atm)]; desc = "Ação comprada + Call vendida ATM — renda de prêmio, limita alta no strike."
    elif nome == "Cash-Secured Put": legs = [("put", -1, katm, pp_atm)]; desc = "Put vendida ATM com caixa reservado — coleta prêmio; risco de comprar a ação no strike."
    elif nome == "Trava de Alta (Bull Call Spread)": legs = [("call", 1, katm, pc_atm), ("call", -1, k_up, pc_up)]; desc = "Call comprada ATM + Call vendida OTM — aposta de alta com custo limitado."
    elif nome == "Trava de Baixa (Bear Put Spread)": legs = [("put", 1, katm, pp_atm), ("put", -1, k_dn, pp_dn)]; desc = "Put comprada ATM + Put vendida OTM — aposta de baixa com custo limitado."
    elif nome == "Straddle Comprado": legs = [("call", 1, katm, pc_atm), ("put", 1, katm, pp_atm)]; desc = "Call + Put compradas no mesmo strike — lucro com grande movimento em qualquer direção."
    else: legs = [("put", -1, k_dn, pp_dn), ("put", 1, k_dn2, pp_dn2), ("call", -1, k_up, pc_up), ("call", 1, k_up2, pc_up2)]; desc = "Iron Condor: puts e calls vendidas com alas compradas — lucro com mercado lateral."
    return legs, desc

def calcular_payoff(legs, S0):
    st_range = np.linspace(S0 * 0.5, S0 * 1.5, 201); vals = []
    for stt in st_range:
        pl = 0.0
        for tipo, lado, K, prem in legs:
            if tipo == "stock": pl += lado * (stt - S0)
            elif tipo == "call": pl += lado * max(stt - K, 0.0) - lado * prem
            else: pl += lado * max(K - stt, 0.0) - lado * prem
        vals.append(pl)
    return st_range, np.array(vals)

def graf_payoff(legs, S0, nome):
    st_range, vals = calcular_payoff(legs, S0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=st_range, y=vals, mode="lines", name="Payoff no vencimento", line=dict(color="royalblue", width=2)))
    fig.add_hline(y=0, line_dash="dot", line_color="black")
    fig.add_vline(x=S0, line_dash="dot", line_color="gray", annotation_text="Preço atual")
    fig.update_layout(title=dict(text=f"<b>{nome} — Payoff no Vencimento</b>", x=0.5), height=420, template="plotly_white", margin=dict(l=60, r=30, t=50, b=60))
    return fig, st_range, vals

def _breakevens(st_range, vals):
    bes = []
    for i in range(1, len(vals)):
        if (vals[i - 1] < 0 < vals[i]) or (vals[i - 1] > 0 > vals[i]):
            d = abs(vals[i - 1]) + abs(vals[i]); f = abs(vals[i - 1]) / d if d > 0 else 0.5
            bes.append(float(st_range[i - 1] + f * (st_range[i] - st_range[i - 1])))
    return bes

def graf_mapa_estrategia(legs, S0, nome):
    st_range, vals = calcular_payoff(legs, S0); bes = _breakevens(st_range, vals)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=st_range, y=vals, mode="lines", name=f"Payoff {nome}", line=dict(color="royalblue", width=3)))
    fig.add_hline(y=0, line_color="black", line_width=1)
    lo, hi = float(st_range[0]), float(st_range[-1])
    if len(bes) >= 2:
        b1, b2 = bes[0], bes[-1]
        fig.add_vrect(x0=lo, x1=b1, fillcolor="red", opacity=0.12, line_width=0, annotation_text="prejuízo", annotation_position="top left")
        fig.add_vrect(x0=b1, x1=b2, fillcolor="green", opacity=0.10, line_width=0, annotation_text="CENÁRIO BOM (lucro)", annotation_position="top")
        fig.add_vrect(x0=b2, x1=hi, fillcolor="red", opacity=0.12, line_width=0, annotation_text="prejuízo", annotation_position="top right")
        fig.add_vline(x=b1, line_dash="dash", line_color="orange", annotation_text=f"BE {b1:.2f}")
        fig.add_vline(x=b2, line_dash="dash", line_color="orange", annotation_text=f"BE {b2:.2f}")
    elif bes:
        be = bes[0]
        fig.add_vrect(x0=lo, x1=be, fillcolor="red", opacity=0.12, line_width=0, annotation_text="CENÁRIO RUIM (prejuízo)", annotation_position="top left")
        fig.add_vrect(x0=be, x1=hi, fillcolor="green", opacity=0.10, line_width=0, annotation_text="CENÁRIO BOM (lucro)", annotation_position="top right")
        fig.add_vline(x=be, line_dash="dash", line_color="orange", annotation_text=f"Breakeven {be:.2f}")
    fig.add_vline(x=S0, line_dash="dot", line_color="gray", annotation_text=f"Preço atual {S0:.2f}")
    vmax = float(vals.max()); vmin = float(vals.min())
    if vmax > 0: fig.add_hline(y=vmax, line_dash="dot", line_color="green", annotation_text=f"Lucro máx {vmax:.2f}")
    if vmin < 0: fig.add_hline(y=vmin, line_dash="dot", line_color="red", annotation_text=f"Prejuízo máx {vmin:.2f}")
    fig.update_layout(title=dict(text=f"<b>{nome} — Mapa de Entrada/Saída e Cenários</b>", x=0.5), height=460, template="plotly_white",
        xaxis_title="Preço do ativo no vencimento", yaxis_title="Lucro/Prejuízo por ação", margin=dict(l=60, r=30, t=50, b=60),
        legend=dict(orientation="h", yanchor="top", y=-0.15, x=0))
    return fig

@st.cache_data(ttl=600, show_spinner=False)
def covered_call_sugerida(ticker, spot):
    try:
        asset = yf.Ticker(ticker); vencs = asset.options
        if not vencs: return None
        hoje = pd.Timestamp.now(); alvo = hoje + pd.Timedelta(days=30)
        venc = min(vencs, key=lambda v: abs((pd.Timestamp(v) - alvo).days))
        oc = asset.option_chain(venc); calls = oc.calls
        otms = calls[calls["strike"] > spot]
        if otms.empty: return None
        row = otms.sort_values("strike").iloc[0]; K = float(row["strike"])
        bp = float(row.get("bid", 0) or 0); ap = float(row.get("ask", 0) or 0)
        prem = (bp + ap) / 2 if bp > 0 and ap > 0 else float(row.get("lastPrice", 0) or 0)
        if prem <= 0: return None
        dte = max((pd.Timestamp(venc) - hoje).days, 1); rend = prem / spot * 100
        return {"venc": venc, "strike": K, "premio": prem, "dte": dte, "rend_pct": rend, "rend_ano": rend * 365 / dte, "sim": False}
    except Exception: return None

def covered_call_simulada(ticker, spot, vol_pct):
    try:
        sigma = vol_pct / 100 if vol_pct > 0 else 0.25
        r = 0.105 if ticker.endswith(".SA") else 0.045
        K = round(spot * 1.05, 2)
        prem = black_scholes(spot, K, 30 / 365, r, sigma, "call")
        if prem <= 0: return None
        rend = prem / spot * 100
        return {"venc": "simulado (30d)", "strike": K, "premio": prem, "dte": 30, "rend_pct": rend, "rend_ano": rend * 365 / 30, "sim": True}
    except Exception: return None

@st.cache_data(ttl=3600, show_spinner=False)
def buscar_dados_ticker(ticker, capital_conta, qtd_desejada, risco_max_desejado, meta_renda_mensal=500):
    try:
        is_future = ticker.endswith("=F") or ticker in ESPECIFICACOES_FUTUROS
        moeda = "R$" if ticker.endswith(".SA") else "$"
        mercado = "BR" if ticker.endswith(".SA") else "US"
        
        hist_1y = buscar_dados_inteligente(ticker, periodo="6y", intervalo="1d")
        hist_1d = buscar_dados_inteligente(ticker, periodo="1mo", intervalo="1d")
        hist_1h_dt = buscar_dados_inteligente(ticker, periodo="3mo", intervalo="1h")
        info = buscar_info_ativo(ticker) or {}
        
        if hist_1y is None or hist_1y.empty or hist_1d is None or hist_1d.empty: 
            return None, None
            
        preco = float(hist_1y['Close'].iloc[-1])
        hv = hist_1y.dropna(subset=['Low', 'High', 'Close'])
        
        min_52w = float(hv['Low'].tail(252).min()) if len(hv) >= 252 else float(hv['Low'].min())
        min_4y = float(hv['Low'].tail(252 * 4).min()) if len(hv) >= 252 * 4 else min_52w
        min_6y = float(hv['Low'].min())
        max_52w = float(hv['High'].tail(252).max()) if len(hv) >= 252 else float(hv['High'].max())
        
        dist_minima_pct = ((preco - min_52w) / min_52w) * 100 if min_52w > 0 else 0.0
        rd = hist_1y['Close'].pct_change().dropna()
        
        vol_30d = float(rd.tail(30).std() * np.sqrt(252) * 100) if len(rd) >= 30 else 0.0
        vol_90d = float(rd.tail(90).std() * np.sqrt(252) * 100) if len(rd) >= 90 else 0.0
        vol_1y = float(rd.std() * np.sqrt(252) * 100) if len(rd) >= 20 else 0.0
        
        beta = float(info.get("beta", 0) or 0)
        class_vol = "BAIXA" if vol_1y < 15 else "MÉDIA" if vol_1y < 30 else "ALTA"
        
        def calcular_atr(df):
            if df.empty or len(df) < 2: return 0.0
            df = df.copy()
            df['TR'] = df.apply(lambda r: max(r['High'] - r['Low'], abs(r['High'] - r['Close']), abs(r['Low'] - r['Close'])), axis=1)
            return float(df['TR'].tail(14).mean())
        
        atr_1d = calcular_atr(hist_1d)
        if atr_1d <= 0: atr_1d = preco * 0.02
        
        if len(hist_1y) >= 200:
            sma200 = float(hist_1y['Close'].rolling(200).mean().iloc[-1])
            d = ((preco - sma200) / sma200) * 100
            status_sma200 = (f"ALTA MACRO (+{d:.1f}%)" if preco >= sma200 else f"BAIXA MACRO ({d:.1f}%)")
        else:
            sma200, status_sma200 = None, "DADOS INSUFICIENTES"
        
        sma200_1h = float(hist_1h_dt['Close'].rolling(200).mean().iloc[-1]) if len(hist_1h_dt) >= 200 else None
        
        multiplier = ESPECIFICACOES_FUTUROS.get(ticker, {}).get("multiplier", 1) if is_future else 1
        margin_req = ESPECIFICACOES_FUTUROS.get(ticker, {}).get("margin", 0) if is_future else 0
        dist_stop = max(atr_1d * 0.5, preco * 0.005) if not is_future else atr_1d * 0.5
        p_sup, p_stop, p_alvo = preco - dist_stop, preco - 2 * dist_stop, preco + dist_stop
        risco_fin = dist_stop * multiplier * qtd_desejada
        
        if is_future and (margin_req * qtd_desejada) > capital_conta:
            ver_dt = "MARGEM INSUFICIENTE"
        elif risco_fin > risco_max_desejado:
            ver_dt = "RISCO ACIMA DO LIMITE"
        else:
            ver_dt = "DENTRO DO GERENCIAMENTO"
        
        eps = float(info.get("trailingEps", 0) or 0)
        bvps = float(info.get("bookValue", 0) or 0)
        peg = float(info.get("pegRatio", 0) or 0)
        ev_ebitda = float(info.get("enterpriseToEbitda", 0) or 0)
        fcf = float(info.get("freeCashflow", 0) or 0)
        shares = float(info.get("sharesOutstanding", 0) or 1)
        roe = float(info.get("returnOnEquity", 0) or 0) * 100
        payout = float(info.get("payoutRatio", 0) or 0) * 100
        divida_ebitda = float(info.get("netDebtToEbitda", 0) or 0)
        fcf_per_share = fcf / shares if shares > 0 else 0
        
        try: 
            asset_temp = yf.Ticker(ticker)
            divs = asset_temp.dividends
        except Exception: 
            divs = pd.Series(dtype=float)
            
        if divs is None: divs = pd.Series(dtype=float)
        if not divs.empty and getattr(divs.index, "tz", None) is not None:
            divs = divs.copy()
            divs.index = divs.index.tz_convert("UTC").tz_localize(None)
        
        meses_mdi = "N/A"
        divs_por_ano = pd.Series(dtype=float)
        cagr_5y = 0.0
        dpa_medio_3y = dpa_medio_4y = dpa_medio_6y = dpa_proj_ttm = 0.0
        
        if not divs.empty:
            divs_por_ano = divs.resample('YE').sum()
            if len(divs_por_ano) > 0:
                ano_atual = pd.Timestamp.now().year
                if len(divs_por_ano) == 1 and divs_por_ano.index[-1].year == ano_atual:
                    cheios = pd.Series(dtype=float)
                else:
                    cheios = divs_por_ano.iloc[:-1] if divs_por_ano.index[-1].year == ano_atual else divs_por_ano
                
                def media_n(n):
                    if len(cheios) == 0: return 0.0
                    val = cheios.tail(n).mean() if len(cheios) >= n else cheios.mean()
                    return float(val) if pd.notna(val) else 0.0
                
                dpa_medio_3y = media_n(3)
                dpa_medio_4y = media_n(4)
                dpa_medio_6y = media_n(6)
                dpa_proj_ttm = float(divs[divs.index >= pd.Timestamp.now() - pd.DateOffset(years=1)].sum())
                
                janela_cagr = cheios.tail(5)
                if len(janela_cagr) >= 5 and janela_cagr.iloc[0] > 0:
                    cagr_5y = min(max(((janela_cagr.iloc[-1] / janela_cagr.iloc[0]) ** (1/5) - 1) * 100, -20), CAGR_MAXIMO)
                else:
                    cagr_5y = 5.0
                
                try:
                    mn = {1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun", 
                          7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez"}
                    top = divs.index.month.value_counts().head(4).index.tolist()
                    meses_mdi = ", ".join(mn[m] for m in top)
                except Exception:
                    pass
        
        dpa_proj_fwd = float(info.get("dividendRate", 0) or 0.0)
        dy_bazin_local = DY_BAZIN_BR if mercado == "BR" else DY_BAZIN_US
        
        if mercado == "BR":
            dpa_proj_ttm_liq = dpa_proj_ttm * (1 - IR_JCP_BR * PCT_JCP_ESTIMADO) if APLICAR_IR_JCP else dpa_proj_ttm
            if dpa_proj_ttm <= 0:
                dpa_proj_ttm = dpa_proj_ttm_liq = dpa_proj_fwd or dpa_medio_4y
        else:
            dpa_proj_ttm_liq = dpa_proj_ttm * (1 - IR_RETIDO_EUA)
            if dpa_proj_ttm <= 0:
                dpa_proj_ttm = dpa_proj_ttm_liq = (dpa_proj_fwd or dpa_medio_4y) * (1 - IR_RETIDO_EUA)
        
        if dpa_proj_fwd <= 0:
            dpa_proj_fwd = dpa_proj_ttm
        
        dys = {
            "atual": (dpa_proj_fwd / preco * 100) if preco > 0 else 0.0,
            "medio_3y": (dpa_medio_3y / preco * 100) if preco > 0 else 0.0,
            "medio_4y": (dpa_medio_4y / preco * 100) if preco > 0 else 0.0,
            "medio_6y": (dpa_medio_6y / preco * 100) if preco > 0 else 0.0,
            "proj_ttm": (dpa_proj_ttm / preco * 100) if preco > 0 else 0.0,
            "proj_liq": (dpa_proj_ttm_liq / preco * 100) if preco > 0 else 0.0,
            "proj_fwd": (dpa_proj_fwd / preco * 100) if preco > 0 else 0.0
        }
        
        tetos = {
            "medio_3y": (dpa_medio_3y / dy_bazin_local if dpa_medio_3y > 0 else 0.0),
            "medio_4y": (dpa_medio_4y / dy_bazin_local if dpa_medio_4y > 0 else 0.0),
            "medio_6y": (dpa_medio_6y / dy_bazin_local if dpa_medio_6y > 0 else 0.0),
            "proj_ttm": (dpa_proj_ttm / dy_bazin_local if dpa_proj_ttm > 0 else 0.0),
            "proj_liq": (dpa_proj_ttm_liq / dy_bazin_local if dpa_proj_ttm_liq > 0 else 0.0),
            "proj_fwd": (dpa_proj_fwd / dy_bazin_local if dpa_proj_fwd > 0 else 0.0)
        }
        
        v_graham = math.sqrt(GRAHAM_FACTOR * eps * bvps) if eps > 0 and bvps > 0 else 0.0
        m_seg_graham = ((v_graham - preco) / v_graham) * 100 if v_graham > 0 else 0.0
        chowder = dys['proj_liq'] + cagr_5y if mercado == "US" else 0.0
        growth = min(max(cagr_5y / 100, 0), 0.08)
        fair_gordon = dpa_proj_fwd / (0.10 - growth) if mercado == "US" and dpa_proj_fwd > 0 and 0.10 > growth else 0.0
        
        niveis = {
            'n1': preco * 0.97 if preco > 0 else 0,
            'n2': min_52w * 1.05 if min_52w > 0 else (sma200 * 0.95 if sma200 else 0),
            'n3': min(tetos['medio_4y'], v_graham) if tetos['medio_4y'] > 0 and v_graham > 0 else (tetos['medio_4y'] or v_graham or tetos['proj_liq'])
        }
        aloc = {'n1_pct': 30, 'n2_pct': 40, 'n3_pct': 30}
        
        simulacao = {}
        if dpa_proj_ttm_liq > 0 and preco > 0:
            meta_anual = meta_renda_mensal * 12
            acoes_nec = meta_anual / dpa_proj_ttm_liq
            inv_inicial = acoes_nec * preco
            for ano in [1, 3, 5, 10]:
                if REINVESTIMENTO_DRIP and cagr_5y > 0:
                    g = 1 + cagr_5y / 100
                    af = acoes_nec * (g ** ano)
                    rf = af * (dpa_proj_ttm_liq * (g ** ano))
                else:
                    af = acoes_nec
                    rf = meta_anual
                simulacao[ano] = {'acoes': af, 'renda_anual': rf, 'renda_mensal': rf / 12}
            simulacao['inicial'] = {'acoes': acoes_nec, 'investimento': inv_inicial, 'renda_mensal': meta_renda_mensal}
        
        fcf_yield = (fcf_per_share / preco) * 100 if preco > 0 else 0
        pts = 0
        
        if not is_future:
            if tetos["proj_liq"] > 0 and preco <= tetos["proj_liq"]: pts += 1
            if v_graham > 0 and preco <= v_graham: pts += 1
            if 0 < peg < 1.0: pts += 1
            if 0 < ev_ebitda < 12: pts += 1
            if fcf_yield >= 5.0: pts += 1
            if roe >= ROE_MIN_SUSTENTAVEL: pts += 1
            
            if mercado == "BR":
                ver_fund = "MUITO ATRATIVO" if pts >= 4 and payout <= PAYOUT_MAX_BR else "MODERADO" if pts >= 2 else "ESTICADO"
            else:
                pl = 90 if ticker in ["O"] else PAYOUT_MAX_US
                ver_fund = "MUITO ATRATIVO" if pts >= 4 and payout <= pl and chowder >= CHOWDER_DEFENSIVE else "MODERADO" if pts >= 2 or chowder >= 10 else "ESTICADO"
        else:
            ver_fund = "N/A"
        
        # ✅ PAYOUT HISTÓRICO REAL (calculado via dividendos vs lucro estimado)
        payout_4y = payout
        payout_6y = payout
        
        if not divs.empty and eps > 0:
            payouts_anuais = []
            for ano_offset in range(1, 7):
                ano_alvo = pd.Timestamp.now().year - ano_offset
                divs_ano = divs[divs.index.year == ano_alvo].sum()
                if divs_ano > 0:
                    lpa_estimado = eps / (1.1 ** (ano_offset - 1))
                    payout_ano = (divs_ano / lpa_estimado) * 100
                    payouts_anuais.append(min(payout_ano, 200))
            
            if len(payouts_anuais) >= 4:
                payout_4y = np.mean(payouts_anuais[:4])
            if len(payouts_anuais) >= 6:
                payout_6y = np.mean(payouts_anuais[:6])
        
        tabela = {
            "Ticker": ticker,
            "Mercado": "🇧🇷" if mercado == "BR" else "🇺🇸",
            "Preço": f"{moeda}{preco:.2f}",
            "Mín 52w": f"{moeda}{min_52w:.2f}",
            "Mín 4y": f"{moeda}{min_4y:.2f}",
            "Mín 6y": f"{moeda}{min_6y:.2f}",
            "Dist. Mín": f"{dist_minima_pct:.1f}%",
            "Stop": f"{moeda}{p_stop:.2f}",
            "Alvo": f"{moeda}{p_alvo:.2f}",
            "DPA Atual": f"{moeda}{dpa_proj_ttm_liq:.4f}",
            "DPA 4y": f"{moeda}{dpa_medio_4y:.4f}",
            "DPA 6y": f"{moeda}{dpa_medio_6y:.4f}",
            "DY Atual": f"{dys['atual']:.2f}%",
            "DY 4y": f"{dys['medio_4y']:.2f}%",
            "DY 6y": f"{dys['medio_6y']:.2f}%",
            "Teto 4y": f"{moeda}{tetos['medio_4y']:.2f}",
            "Teto 6y": f"{moeda}{tetos['medio_6y']:.2f}",
            "Graham": f"{moeda}{v_graham:.2f}" if v_graham > 0 else "N/A",
            "ROE": f"{roe:.1f}%",
            "Payout": f"{payout:.1f}%",
            "Payout 4y": f"{payout_4y:.1f}%",
            "Payout 6y": f"{payout_6y:.1f}%",
            "MDI": meses_mdi,
            "Veredito": ver_fund,
            "Vol 1y": f"{vol_1y:.1f}%",
            "Beta": f"{beta:.2f}" if beta else "N/A"
        }
        
        if mercado == "US":
            tabela["Chowder"] = f"{chowder:.1f}"
            tabela["Fair Value"] = f"${fair_gordon:.2f}" if fair_gordon > 0 else "N/A"
        
        analise = {
            "ticker": ticker,
            "is_future": is_future,
            "moeda": moeda,
            "mercado": mercado,
            "preco": preco,
            "min_52w": min_52w,
            "min_4y": min_4y,
            "min_6y": min_6y,
            "max_52w": max_52w,
            "dist_minima_pct": dist_minima_pct,
            "p_sup": p_sup,
            "p_stop": p_stop,
            "p_alvo": p_alvo,
            "ver_dt": ver_dt,
            "sma200": sma200,
            "status_sma200": status_sma200,
            "sma200_1h": sma200_1h,
            "roe": roe,
            "payout": payout,
            "payout_4y": payout_4y,
            "payout_6y": payout_6y,
            "divida_ebitda": divida_ebitda,
            "eps": eps,
            "bvps": bvps,
            "fcf_per_share": fcf_per_share,
            "meses_mdi": meses_mdi,
            "dpa_medio_3y": dpa_medio_3y,
            "dpa_medio_4y": dpa_medio_4y,
            "dpa_medio_6y": dpa_medio_6y,
            "dpa_proj_ttm_liq": dpa_proj_ttm_liq,
            "tetos": tetos,
            "dys": dys,
            "divs_por_ano": divs_por_ano,
            "v_graham": v_graham,
            "m_seg_graham": m_seg_graham,
            "ver_fund": ver_fund,
            "hist_1y": hist_1y,
            "hist_1h_dt": hist_1h_dt,
            "cagr_5y": cagr_5y,
            "chowder_score": chowder,
            "fair_value_gordon": fair_gordon,
            "beta": beta,
            "vol_30d": vol_30d,
            "vol_90d": vol_90d,
            "vol_1y": vol_1y,
            "class_vol": class_vol,
            "niveis_compra": niveis,
            "alocacao_nivel": aloc,
            "simulacao_renda": simulacao,
            "capital_conta": capital_conta,
            "peg": peg,
            "ev_ebitda": ev_ebitda,
            "fcf_yield": fcf_yield
        }
        
        return tabela, analise
    except Exception as e:
        logging.error(f"Erro em buscar_dados_ticker: {e}")
        return None, None

@st.cache_data(ttl=3600, show_spinner=False)
def buscar_payout_completo(ticker, mercado):
    res = {"payout_ttm": None, "payout_ultimo_ano": None, "payout_medio_4y": None, "dpa_4y": None, "historico": {}}
    try:
        sigla = sigla_busca_yfinance(ticker, mercado)
        asset = yf.Ticker(sigla)
        info = asset.info or {}
        pt = info.get("payoutRatio", None)
        res["payout_ttm"] = float(pt) * 100 if pt is not None else None
        divs = asset.dividends
        dpa_ano = pd.Series(dtype=float)
        if divs is not None and not divs.empty:
            if getattr(divs.index, "tz", None) is not None:
                divs = divs.copy(); divs.index = divs.index.tz_convert("UTC").tz_localize(None)
            dpa_ano = divs.resample("YE").sum()
            ano_atual = pd.Timestamp.now().year
            cheios = dpa_ano.iloc[:-1] if (len(dpa_ano) > 1 and dpa_ano.index[-1].year == ano_atual) else dpa_ano
            if not cheios.empty:
                res["dpa_4y"] = float(cheios.tail(4).mean()) if len(cheios) >= 4 else float(cheios.mean())
        eps_ano = pd.Series(dtype=float)
        try:
            fin = asset.income_stmt
            if fin is not None and not fin.empty:
                for label in ["Diluted EPS", "Basic EPS"]:
                    if label in fin.index:
                        row = fin.loc[label].dropna()
                        row.index = pd.to_datetime(row.index).year
                        eps_ano = row.groupby(row.index).last()
                        break
        except Exception: pass
        if not dpa_ano.empty and not eps_ano.empty:
            anos = sorted([a for a in set(dpa_ano.index.year) & set(eps_ano.index)
                         if a < pd.Timestamp.now().year], reverse=True)
            hist = {}
            for a_ in anos[:6]:
                e = float(eps_ano.loc[a_]); d = float(dpa_ano[dpa_ano.index.year == a_].sum())
                if e > 0: hist[a_] = round(d / e * 100, 1)
            res["historico"] = hist
            vals = list(hist.values())
            if vals:
                res["payout_ultimo_ano"] = vals[0]
                res["payout_medio_4y"] = round(sum(vals[:4]) / len(vals[:4]), 1)
    except Exception: pass
    return res

def enriquecer_top10(top10):
    def _fetch(e):
        try:
            info = buscar_info_ativo(sigla_busca_yfinance(e["ticker"], e["mercado"]))
            e["payout_ttm"] = info.get("payoutRatio", 0) * 100 if info.get("payoutRatio") else None
            e["dpa_medio_4y"] = info.get("dividendRate", 0)
        except:
            e["payout_ttm"] = None
            e["dpa_medio_4y"] = None
    
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(_fetch, top10))

def _buscar_payout_paralelo(pares):
    if not pares: return []
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(lambda p: buscar_payout_completo(p[0], p[1]), pares))

@st.cache_data(ttl=3600, show_spinner=False)
def analisar_payout_dpa(sigla, mercado):
    r = {"sigla": sigla, "mercado": mercado}
    try:
        asset = yf.Ticker(sigla)
        info = asset.info or {}
        roe = info.get("returnOnEquity", None)
        r["roe"] = float(roe) * 100 if roe is not None else None
        
        hist = buscar_dados_inteligente(sigla, periodo="5y", intervalo="1d")
        if hist is None or hist.empty: return None
        
        r["preco"] = float(hist["Close"].iloc[-1])
        r["min_52w"] = float(hist["Low"].tail(252).min())
        r["max_52w"] = float(hist["High"].tail(252).max())
        ano_atual = pd.Timestamp.now().year
        mins = hist["Low"].resample("YE").min()
        r["mins_anuais"] = {ts.year: float(v) for ts, v in mins.items()}
        cheios_min = [v for a, v in sorted(r["mins_anuais"].items()) if a < ano_atual]
        r["min_media_4y"] = float(np.mean(cheios_min[-4:])) if cheios_min else None
        
        try:
            divs = asset.dividends
        except Exception:
            divs = pd.Series(dtype=float)
            
        if divs is None or divs.empty: return None
        if getattr(divs.index, "tz", None) is not None:
            divs = divs.copy(); divs.index = divs.index.tz_convert("UTC").tz_localize(None)
        dpa_ano = divs.resample("YE").sum()
        cheios = dpa_ano.iloc[:-1] if (len(dpa_ano) > 1 and dpa_ano.index[-1].year == ano_atual) else dpa_ano
        r["dpa_este_ano"] = float(divs[divs.index.year == ano_atual].sum())
        r["dpa_ttm"] = float(divs[divs.index >= pd.Timestamp.now() - pd.DateOffset(years=1)].sum())
        r["dpa_4y"] = float(cheios.tail(4).mean()) if len(cheios) >= 1 else 0.0
        r["dpa_proj"] = float(info.get("dividendRate", 0) or 0) or r["dpa_ttm"]
        eps_ano = pd.Series(dtype=float)
        try:
            fin = asset.income_stmt
            if fin is not None and not fin.empty:
                for label in ["Diluted EPS", "Basic EPS"]:
                    if label in fin.index:
                        row_ = fin.loc[label].dropna()
                        row_.index = pd.to_datetime(row_.index).year
                        eps_ano = row_.groupby(row_.index).last()
                        break
        except Exception: pass
        payouts = {}
        for ts in cheios.index:
            ano = ts.year
            e = float(eps_ano.loc[ano]) if ano in eps_ano.index else np.nan
            d = float(cheios.loc[ts])
            if e and e > 0 and d > 0: payouts[ano] = d / e * 100
        r["payout_4y"] = float(np.mean(list(dict(sorted(payouts.items())).values())[-4:])) if payouts else None
        pt = info.get("payoutRatio", None)
        r["payout_atual"] = float(pt) * 100 if pt is not None else None
        eps_ttm = info.get("trailingEps", 0) or 0
        if r["payout_atual"] is None and eps_ttm > 0:
            r["payout_atual"] = r["dpa_ttm"] / eps_ttm * 100
        dy_bazin = DY_BAZIN_BR if mercado == "BR" else DY_BAZIN_US
        r["dy_bazin"] = dy_bazin
        r["teto_4y"] = r["dpa_4y"] / dy_bazin if r["dpa_4y"] > 0 else None
        r["teto_proj"] = r["dpa_proj"] / dy_bazin if r["dpa_proj"] > 0 else None
        r["margem_teto_4y"] = (r["teto_4y"] - r["preco"]) / r["preco"] * 100 if r["teto_4y"] else None
        r["margem_teto_proj"] = (r["teto_proj"] - r["preco"]) / r["preco"] * 100 if r["teto_proj"] else None
        r["abaixo_teto"] = bool(r["preco"] <= r["teto_proj"]) if r["teto_proj"] else False
        r["dy_proj"] = r["dpa_proj"] / r["preco"] * 100 if r["preco"] > 0 else 0.0
        r["cresc_dpa"] = (r["dpa_proj"] / r["dpa_4y"] - 1) * 100 if r["dpa_4y"] > 0 else 0.0
        rng_ = r["max_52w"] - r["min_52w"]
        r["pos_range"] = (r["preco"] - r["min_52w"]) / rng_ * 100 if rng_ > 0 else 50.0
        r["delta_payout"] = (r["payout_atual"] - r["payout_4y"]) if (r["payout_atual"] and r["payout_4y"]) else None
        r["dist_min_atual"] = (r["preco"] / r["min_52w"] - 1) * 100 if r["min_52w"] else None
        r["dist_min_4y"] = (r["preco"] / r["min_media_4y"] - 1) * 100 if r["min_media_4y"] else None
    except Exception:
        return None
    return r

def score_payout(r):
    s = 0.0
    roe = r.get("roe")
    if roe is not None:
        if roe >= 15: s += 20
        elif roe >= ROE_MIN_PREMIUM: s += 15
        elif roe >= 8: s += 8
        else: s -= 10
    pa = r.get("payout_atual")
    if pa:
        if pa <= PAYOUT_MAX_PREMIUM: s += 25
        elif pa <= 90: s += 15
        elif pa <= 100: s += 5
        else: s -= 25
    s += min(max(r.get("dy_proj", 0), 0), 10) * 1.5
    m = r.get("margem_teto_proj")
    if m is not None:
        if m >= 25: s += 20
        elif m >= 10: s += 15
        elif m >= 0: s += 10
        else: s -= 15
    d = r.get("delta_payout")
    if d is not None:
        if d <= 0: s += 10
        elif d <= 10: s += 5
        elif d > 25: s -= 15
    s += max(min(r.get("cresc_dpa", 0), 15), -15)
    dm = r.get("dist_min_4y")
    if dm is not None:
        if dm <= 5: s += 10
        elif dm <= 15: s += 6
        elif dm <= 30: s += 2
    return round(max(s, 0), 1)

def veredito_payout(r):
    roe = r.get("roe"); pa = r.get("payout_atual") or 0
    d = r.get("delta_payout"); g = r.get("cresc_dpa", 0)
    premium = (roe is not None and roe >= ROE_MIN_PREMIUM and pa <= PAYOUT_MAX_PREMIUM)
    if pa > 100 or (d is not None and d > 25): base = "🚨 RISCO DE CORTE"
    elif pa > 90: base = "⚠️ ALERTA"
    elif premium and g > 5: base = "🏆 PREMIUM CRESCENDO"
    elif premium: base = "✅ PREMIUM"
    elif roe is not None and roe >= ROE_MIN_PREMIUM and pa <= 80: base = "🟢 QUALIDADE"
    elif pa <= 80: base = " ACEITÁVEL"
    else: base = "⚪ NEUTRO"
    m = r.get("margem_teto_proj")
    teto = " | ✅ ABAIXO DO TETO" if (m is not None and m >= 0) else " | ❌ ACIMA DO TETO"
    return base + teto

@st.cache_data(ttl=1800, show_spinner=False)
def garimpo_minimas(mercado_filtro):
    resultados = []
    alvos = [(sigla_busca_yfinance(e['ticker'], e['mercado']), e['ticker'], e['mercado'], e['dpa_projetivo'], e['preco_teto'], e['categoria'])
        for e in EMPRESAS_LISTA_TODAS if (not mercado_filtro or e['mercado'] == mercado_filtro) and e['preco'] > 0 and e['dy_projetivo'] > 0]
    for i in range(0, len(alvos), 50):
        lote_info = alvos[i:i + 50]; lote = [t[0] for t in lote_info]
        try: dados = yf.download(lote, period="1y", interval="1d", group_by='ticker', progress=False, threads=True)
        except Exception: continue
        for t, tk, mk, dpa_local, teto_local, cat in lote_info:
            try:
                if isinstance(dados.columns, pd.MultiIndex):
                    if t not in dados.columns.get_level_values(0): continue
                    hist = dados[t]
                else: hist = dados
                if hist.empty or 'Close' not in hist.columns: continue
                hist = hist.dropna(subset=['Low', 'Close', 'High'])
                if len(hist) < 20: continue
                mn52 = float(hist['Low'].min()); mx52 = float(hist['High'].max()); pc = float(hist['Close'].iloc[-1])
                delta = hist['Close'].diff()
                ganho = delta.where(delta > 0, 0.0).rolling(14).mean().iloc[-1]
                perda = (-delta.where(delta < 0, 0.0)).rolling(14).mean().iloc[-1]
                rsi = 100 - (100 / (1 + ganho / perda)) if perda and perda > 0 else 100.0
                if pd.isna(rsi): rsi = 50.0
                draw = ((pc - mx52) / mx52) * 100 if mx52 > 0 else 0.0
                yld = (dpa_local / pc * 100) if pc > 0 and dpa_local > 0 else 0.0
                dist = ((pc - mn52) / mn52) * 100 if mn52 > 0 else 0.0
                score = dist + (rsi / 2) - (yld * 2)
                if dist < 2.0 and rsi < 40: status = "NO FUNDO"
                elif dist < 5.0 or rsi < 35: status = "PRÓX. FUNDO"
                elif dist < 15.0 and rsi < 50: status = "RECUPERANDO"
                elif draw < -40: status = "EM QUEDA"
                else: status = "ESTÁVEL"
                resultados.append({'Ticker': tk, 'Mercado': mk, 'Categoria': cat, 'Status': status, 'Preço': round(pc, 2),
                    'Mín 52w': round(mn52, 2), 'Dist Mín %': round(dist, 1), 'Draw ATH %': round(draw, 1), 'RSI': round(rsi, 1),
                    'Yield %': round(yld, 2), 'Teto': teto_local, 'Abaixo Teto': pc <= teto_local if teto_local > 0 else False, 'Score': round(score, 1)})
            except Exception: continue
    resultados.sort(key=lambda x: x['Score'])
    top20 = resultados[:20]
    pares = [(r['Ticker'], r['Mercado']) for r in top20]
    outs = _buscar_payout_paralelo(pares)
    for r, o in zip(top20, outs):
        r['Payout Atual %'] = o["payout_ttm"]
        r['Payout Méd 4y %'] = o["payout_medio_4y"]
    return top20

def _sanear_nome_sheet(nome):
    nome = re.sub(r'[\\/*?\[\]:]', '', str(nome))
    return (nome[:31] or "Sheet")

def botao_relatorio(key, nome_arquivo, titulo, linhas, df_extra=None):
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine='openpyxl') as w:
        pd.DataFrame({"Relatorio": [titulo] + list(linhas)}).to_excel(w, sheet_name=_sanear_nome_sheet(titulo), index=False)
        if df_extra is not None: df_extra.to_excel(w, sheet_name="Dados", index=False)
    st.download_button("📊 Baixar relatório (Excel)", out.getvalue(), f"{nome_arquivo}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=key)

def _melhor_combo(cands, orc):
    melhor = None
    for k in (3, 2, 1):
        if len(cands) < k: continue
        for combo in combinations(range(len(cands)), k):
            parte = orc / k; ok = True; inv = 0.0; rend = 0.0; det = []
            for i in combo:
                c = cands[i]; p = c['preco']
                if p <= 0 or parte < p: ok = False; break
                q = int(parte // p)
                if q < 1: ok = False; break
                inv += q * p; rend += q * p * c['dy'] / 100; det.append(f"{q}x {c['ticker']}")
            if ok and inv > 0 and (melhor is None or rend > melhor['rend']): melhor = {'rend': rend, 'inv': inv, 'det': det}
        if melhor: break
    return melhor

def comentario_analista(lista, moeda, titulo, capital_usuario=0):
    cands = [c for c in lista if c.get('preco', 0) > 0 and c.get('dy', 0) > 0][:12]
    if not cands: return None
    tiers = [100, 300, 500, 1000, 2500, 5000]
    cu = int(capital_usuario) if capital_usuario else 0
    if cu >= 50 and cu not in tiers: tiers.append(cu)
    tiers = sorted(tiers)
    L = [f"**{titulo}**"]
    for tier in tiers:
        r = _melhor_combo(cands, tier)
        if not r: continue
        yld = r['rend'] / r['inv'] * 100 if r['inv'] > 0 else 0
        star = "⭐ " if tier == cu else ""
        L.append(f"- {star}**{moeda}{tier:,}**: {' + '.join(r['det'])} → investido {moeda}{r['inv']:,.0f} | renda ~{moeda}{r['rend']:.1f}/ano ({moeda}{r['rend']/12:.1f}/mês) | yield {yld:.1f}%")
    if len(L) == 1: return None
    return "\n".join(L)

def md_radar(a):
    beta = a.get('beta', 0)
    bt = f"{beta:.2f} ({'MUITO DEFENSIVA' if beta < 0.7 else 'DEFENSIVA' if beta < 1.0 else 'NEUTRA' if beta < 1.3 else 'AGRESSIVA'})" if beta > 0 else "N/D"
    vs = 1 if a['vol_1y'] < 15 else 2 if a['vol_1y'] < 30 else 3
    bs = 1 if 0 < beta < 1.0 else 2 if beta < 1.5 else 3
    ps = 1 if a['payout'] < 60 else 2 if a['payout'] < 90 else 3
    r = vs + bs + ps
    cl = "BAIXO RISCO (defensivo)" if r <= 3 else "RISCO MODERADO" if r <= 6 else "ALTO RISCO (especulativo)"
    return (f"- Beta: **{bt}** | Vol 30d: **{a['vol_30d']:.2f}%** | Vol 1y: **{a['vol_1y']:.2f}%** ({a['class_vol']})\n"
        f"- SCORE DE RISCO: **{r}/9** — {cl}")

def md_estrategia(a):
    m = a['moeda']; nc = a['niveis_compra']; al = a['alocacao_nivel']; cap = a.get('capital_conta', 10000)
    L = [f"**Capital disponível:** {m}{cap:,.2f}\n"]
    for nome, kn, kp, em, desc in [("Nível 1 (Agressivo)", 'n1', 'n1_pct', "🟢", "Preço atual -3%"),
        ("Nível 2 (Moderado)", 'n2', 'n2_pct', "🟡", "Próximo da mínima anual/MM200"),
        ("Nível 3 (Conservador)", 'n3', 'n3_pct', "🔴", "Teto Bazin/Graham")]:
        pn = nc[kn]; pct = al[kp]; va = cap * pct / 100; qa = va / pn if pn > 0 else 0
        st_ = "✅ JÁ ATINGIDO" if a['preco'] <= pn else f"⏳ Aguardar recuo de {((a['preco'] - pn) / a['preco'] * 100):+.1f}%"
        L.append(f"- {em} **{nome}**: {m}{pn:.2f} | {pct}% = {m}{va:,.2f} | {qa:.0f} ações — {desc} | {st_}")
    return "\n".join(L)

def md_bear_bull(a):
    m, p = a['moeda'], a['preco']
    cat = EMPRESAS_DICT.get(a['ticker'], {}).get('categoria', '').upper()
    alvo_bull = a['max_52w']
    cagr_otim = min(a['cagr_5y'] + 5.0, CAGR_MAXIMO)
    dpa_bull = a['dpa_proj_ttm_liq'] * (1 + cagr_otim / 100)
    dy_bull = (dpa_bull / alvo_bull * 100) if alvo_bull > 0 else 0
    upside = ((alvo_bull - p) / p * 100) if p > 0 else 0
    L = [f"**CENÁRIO BULL (Expansão de Múltiplos)**",
        f"- Alvo: {m}{alvo_bull:.2f} | Upside: **{upside:+.1f}%**",
        f"- DPA Projetado (CAGR {a['cagr_5y']:.1f}% +5%): {m}{dpa_bull:.4f}",
        f"- DY no Alvo: {dy_bull:.2f}%"]
    alvo_base = a['min_52w']
    if a['sma200'] and a['sma200'] < alvo_base: alvo_base = a['sma200']
    cb, rt = 0, "BAIXO"
    if a['payout'] > 90 or a['divida_ebitda'] > 4.0: rt, cb = "ALTO", 30
    elif a['payout'] > 75 or a['divida_ebitda'] > 3.0: rt, cb = "MODERADO", 15
    cs, aj, tese = 0, 1.0, "Setor genérico (sem choque específico)."
    if cat in ["BANCO"]: cs, aj, tese = 15, 0.95, "BANCO: Choque de Inadimplência (PDD)."
    elif cat in ["MAT", "MLP"]: cs, aj, tese = 25, 0.85, "COMMODITY: Choque de Preço Internacional."
    elif cat in ["ENERGIA", "UTIL"]: cs, aj, tese = 5, 0.95, "ELÉTRICA/UTIL: Choque de Juros."
    elif cat in ["REIT", "BDC"]: cs, aj, tese = 15, 0.90, "REAL ESTATE/BDC: Choque de Vacância."
    elif cat in ["SEGURO"]: cs, aj, tese = 10, 0.95, "SEGURO: Choque de Sinistralidade."
    elif cat in ["CONS", "IND"]: cs, aj, tese = 10, 0.95, "CONSUMO/IND: Choque de Margem e Inflação."
    ct = min(cb + cs, 70)
    dpa_st = a['dpa_proj_ttm_liq'] * (1 - ct / 100)
    alvo_bear = alvo_base * aj
    dy_bear = (dpa_st / alvo_bear * 100) if alvo_bear > 0 else 0
    downside = ((alvo_bear - p) / p * 100) if p > 0 else 0
    L += ["", f"**CENÁRIO BEAR (Estresse + Choque Setorial)**",
        f"- Base: Payout {a['payout']:.0f}% | Dívida/EBITDA {a['divida_ebitda']:.1f}x → Risco {rt} (-{cb}%)",
        f"- Macro: {tese}",
        f"- Suporte Estressado: {m}{alvo_bear:.2f} | Downside: **{downside:+.1f}%**",
        f"- DY no Suporte (DPA cortado {ct}%): {dy_bear:.2f}%", ""]
    assimetria = 99.99 if downside >= 0 else abs(upside / downside)
    L.append(f"**ASSIMETRIA: {assimetria:.2f}x**")
    if assimetria >= 2.5: L.append("🟢 EXCELENTE — Aporte cheio recomendado."); vered = "COMPRA AGRESSIVA"
    elif assimetria >= 1.5: L.append("🟡 BOM — Aporte fracionado (Preço Médio)."); vered = "COMPRA FRACIONADA"
    else: L.append("🔴 RUIM — Aguardar."); vered = "AGUARDAR / HOLD"
    return "\n".join(L), vered

def md_simulador(a, meta):
    m = a['moeda']; sim = a['simulacao_renda']
    if not sim or 'inicial' not in sim: return None
    L = [f"- Meta: {m}{meta:,.2f}/mês | DPA líq: {m}{a['dpa_proj_ttm_liq']:.4f} | CAGR 5y: {a['cagr_5y']:.1f}%",
        f"- INVESTIMENTO INICIAL: **{sim['inicial']['acoes']:,.0f} ações = {m}{sim['inicial']['investimento']:,.2f}**", "",
        "| Ano | Ações | Renda Anual | Renda Mensal |", "|---|---|---|---|"]
    for ano in [1, 3, 5, 10]:
        if ano in sim: s = sim[ano]; L.append(f"| {ano} | {s['acoes']:,.0f} | {m}{s['renda_anual']:,.2f} | {m}{s['renda_mensal']:,.2f} |")
    return "\n".join(L)

def md_parecer_recomendacao(a, vered):
    m, p = a['moeda'], a['preco']
    L = [f"**PARECER CNPI/CFA**",
        f"- Valuation: {'✅ Abaixo dos tetos (Proj: ' + m + format(a['tetos']['proj_liq'], '.2f') + ')' if p <= a['tetos']['proj_liq'] else '❌ Acima dos tetos'}",
        f"- Chowder Score: **{a['chowder_score']:.1f}** (Yield {a['dys']['proj_liq']:.1f}% + CAGR {a['cagr_5y']:.1f}%)" if a['mercado'] == "US" else "",
        f"- ROE: {a['roe']:.1f}% | Payout: {a['payout']:.1f}% | Dívida/EBITDA: {a['divida_ebitda']:.1f}x", "",
        f"**RECOMENDAÇÃO LÓGICA**",
        f"- Macro (1d): {a['status_sma200']}",
        f"- Longo prazo (MDI): {'✅ COMPRAR via MDI' if vered == 'COMPRA AGRESSIVA' else '🟡 MONTAR POSIÇÃO' if vered == 'COMPRA FRACIONADA' else '❌ EVITAR novas compras'}",
        f"- Trader: {'✅ VIÉS COMPRADOR' if a['sma200_1h'] and p >= a['sma200_1h'] else '❌ SEM LONG AGORA'} (entrada {m}{a['p_sup']:.2f} | stop {m}{a['p_stop']:.2f} | alvo {m}{a['p_alvo']:.2f})"]
    return "\n".join([x for x in L if x != ""])

try:
    from motor_ml import ClassificadorDeMercado
    HAS_ML = True
except Exception:
    HAS_ML = False

st.title("Analisador Fundamentalista de Ações")
st.markdown(f"🇧🇷 Brasil (B3) + 🇺🇸 EUA | **Teto Bazin:  {DY_BAZIN_BR * 100:.0f}% | 🇺 {DY_BAZIN_US * 100:.0f}%** | **PREMIUM: ROE ≥{ROE_MIN_PREMIUM:.0f}% + payout ≤{PAYOUT_MAX_PREMIUM:.0f}%** | Bear & Bull | Opções | Day Trade | ML")

with st.sidebar:
    st.header("Parâmetros")
    mercado = st.selectbox("Mercado", ["BR", "US", "BOTH"])
    capital = st.number_input("Capital", value=10000.0)
    qtd = st.number_input("Quantidade", value=10, step=1)
    meta = st.number_input("Meta Mensal", value=500.0)
    risco_pct = st.number_input("Risco por trade (%)", value=1.0, step=0.1, min_value=0.1, max_value=10.0)
    st.markdown("---")
    st.header("Raio-X")
    ticker_input = st.text_input("Ticker (ex: TAEE11, O, FLO):").upper()
    btn_analisar = st.button("Analisar Ativo", type="primary")

mf = None if mercado == "BOTH" else mercado
aba1, aba2, aba3, aba4, aba5, aba6, aba7, aba8, aba9, aba10 = st.tabs(["Rankings & Garimpo", "Calendário MDI", "Renda Todo Mês", "Raio-X Individual", "Opções", "Minha Carteira", "Comparador", "⚡ Day Trade", "💰 Payout & DPA", "🤖 ML em Tempo Real"])

with aba1:
    st.subheader("TOP 20 — Melhores Tetos de Preço por Setor")
    
    mercado_ranking = st.radio("Selecione o mercado:", ["Todos", "🇷 Brasil (B3)", "🇸 EUA"], horizontal=True)
    setores_disponiveis = ["Todos", "Bancos", "Energia", "Saneamento", "Seguros", "Telecom"]
    setor_selecionado = st.selectbox("Selecione o setor:", setores_disponiveis)
    
    if mercado_ranking == "🇧🇷 Brasil (B3)":
        candidatos_base = [e for e in EMPRESAS_LISTA_TODAS if e["mercado"] == "BR"]
    elif mercado_ranking == "🇺🇸 EUA":
        candidatos_base = [e for e in EMPRESAS_LISTA_TODAS if e["mercado"] == "US"]
    else:
        candidatos_base = EMPRESAS_LISTA_TODAS
    
    if setor_selecionado != "Todos":
        setor_map = {
            "Bancos": ["BANCO", "FIN"],
            "Energia": ["ENERGIA", "UTIL"],
            "Saneamento": ["UTIL", "SANEAMENTO"],
            "Seguros": ["SEGURO"],
            "Telecom": ["TELECOM"]
        }
        setores_alvo = setor_map.get(setor_selecionado, [])
        candidatos_base = [e for e in candidatos_base if any(s in e.get("categoria", "").upper() for s in setores_alvo)]
    
    cand = [dict(e, margem_teto=(e['preco_teto'] - e['preco']) / e['preco'] * 100) 
            for e in candidatos_base if e['preco'] > 0 and 0 < e['dy_projetivo'] <= DY_MAX_SANIDADE]
    
    top20 = sorted(cand, key=lambda x: x['margem_teto'], reverse=True)[:20]
    
    if st.checkbox("🔎 Enriquecer com Payout (atual + méd 4y) e DPA real (Yahoo — ~3s)"):
        with st.spinner("Consultando Yahoo Finance..."):
            enriquecer_top10(top20)
    else:
        for e in top20:
            e.setdefault('dpa_medio_4y', None)
            e.setdefault('payout_ttm', None)
            e.setdefault('payout_medio_4y', None)

    for e in top20:
        e.setdefault('freq_label', e.get('frequencia', 'N/D'))

    df_top20 = pd.DataFrame(top20)[['ticker', 'empresa', 'categoria', 'preco', 'preco_teto', 
                                     'margem_teto', 'dy_projetivo', 'dpa_medio_4y', 
                                     'payout_ttm', 'payout_medio_4y', 'freq_label']].copy()

    df_top20['payout_ttm'] = df_top20['payout_ttm'].apply(_fmt_payout)
    df_top20['payout_medio_4y'] = df_top20['payout_medio_4y'].apply(_fmt_payout)
    df_top20['dpa_medio_4y'] = df_top20['dpa_medio_4y'].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "—")
    
    st.dataframe(df_top20.rename(columns={
        'ticker': 'Ticker', 'empresa': 'Empresa', 'categoria': 'Categoria',
        'preco': 'Preço', 'preco_teto': 'Teto', 'margem_teto': 'Margem %',
        'dy_projetivo': 'DY %', 'dpa_medio_4y': 'DPA Méd 4y (real)',
        'payout_ttm': 'Payout Atual (%)', 'payout_medio_4y': 'Payout Méd 4y (%)',
        'freq_label': 'Freq'
    }), width='stretch', hide_index=True)
    
    st.caption("💡 **Payout Atual** = TTM | **Payout Méd 4y** = média 4 anos. < 60% saudável | 60–90% alerta ️ | > 100% 🚨.")
    
    st.markdown("### Comentário do Analista — Top 20 Setorial")
    for mk_, moi_ in (("BR", "R$"), ("US", "$")):
        sub = [{'ticker': e['ticker'], 'preco': e['preco'], 'dy': e['dy_projetivo']} for e in top20 if e['mercado'] == mk_]
        txt = comentario_analista(sub, moi_, f"Carteiras sugeridas ({setor_selecionado})", capital)
        if txt: st.markdown(txt)
    
    botao_relatorio("rel_rank", "relatorio_rankings", f"Rankings {setor_selecionado} — Relatório",
                    [f"{e['ticker']}: teto {e['preco_teto']} | margem {e['margem_teto']:.1f}%" for e in top20], pd.DataFrame(top20))
    
    st.markdown("---")
    st.subheader("GARIMPO DE MÍNIMAS (Top 20 próximas da mínima anual)")
    
    if st.button("Escanear mínimas agora (pode levar ~1 min)"):
        with st.spinner("Escaneando 52 semanas + payout atual/médio..."):
            st.session_state['garimpo'] = garimpo_minimas(mf)
    
    if 'garimpo' in st.session_state and st.session_state['garimpo']:
        df_garimpo = pd.DataFrame(st.session_state['garimpo']).copy()
        df_garimpo['Payout Atual %'] = df_garimpo['Payout Atual %'].apply(_fmt_payout)
        df_garimpo['Payout Méd 4y %'] = df_garimpo['Payout Méd 4y %'].apply(_fmt_payout)
        
        colunas_garimpo = ['Ticker', 'Mercado', 'Categoria', 'Status', 'Preço', 'Mín 52w',
                          'Dist Mín %', 'Draw ATH %', 'RSI', 'Yield %', 'Payout Atual %',
                          'Payout Méd 4y %', 'Teto', 'Abaixo Teto', 'Score']
        colunas_garimpo = [c for c in colunas_garimpo if c in df_garimpo.columns]
        
        st.dataframe(df_garimpo[colunas_garimpo], width='stretch', hide_index=True)
        st.caption("💡 **Payout Atual** = TTM | **Payout Méd 4y** = média de 4 anos.")
        
        st.markdown("### Comentário do Analista — Garimpo de Mínimas")
        for mk_, moi_ in (("BR", "R$"), ("US", "$")):
            sub = [{'ticker': r['Ticker'], 'preco': r['Preço'], 'dy': r['Yield %']} for r in st.session_state['garimpo'] if r.get('Mercado') == mk_]
            txt = comentario_analista(sub, moi_, "Carteiras sugeridas", capital)
            if txt: st.markdown(txt)
        
        botao_relatorio("rel_garimpo", "relatorio_garimpo", "Garimpo de Mínimas — Relatório", [], df_garimpo)

with aba2:
    st.subheader("RESUMO MDI — pagamentos por mês")
    cal = calendario_mdi(mf)
    counts = [len(cal[m]) for m in MESES_ANO]
    tops = [f"{cal[m][0]['ticker']} ({cal[m][0]['dy_projetivo']:.1f}%)" if cal[m] else "" for m in MESES_ANO]
    fig = go.Figure(go.Bar(x=MESES_ANO, y=counts, marker_color='teal', text=[str(c) for c in counts], textposition='outside'))
    fig.update_layout(height=380, template='plotly_white')
    st.plotly_chart(fig, width='stretch')
    mensais = {e['ticker'] for m in cal for e in cal[m] if e.get('frequencia') == 'M'}
    freqs = {e['ticker'] for m in cal for e in cal[m] if e.get('frequencia') in ('B', 'T', 'T1', 'T2', 'T3')}
    mods = {e['ticker'] for m in cal for e in cal[m] if e.get('frequencia') not in ('M', 'B', 'T', 'T1', 'T2', 'T3')}
    c1, c2, c3 = st.columns(3)
    c1.metric("Pagadoras MENSAL", len(mensais)); c2.metric("FREQUENTES (B/T)", len(freqs)); c3.metric("MODERADAS (S/A)", len(mods))
    for mes in MESES_ANO:
        with st.expander(f"{mes} — {len(cal[mes])} pagamento(s)" + (f" | TOP: {tops[MESES_ANO.index(mes)]}" if tops[MESES_ANO.index(mes)] else "")):
            if cal[mes]:
                st.dataframe(pd.DataFrame(cal[mes])[['ticker', 'empresa', 'preco', 'dy_projetivo', 'freq_label', 'categoria']]
                    .rename(columns={'ticker': 'Ticker', 'empresa': 'Empresa', 'preco': 'Preço', 'dy_projetivo': 'DY Proj %', 'freq_label': 'Freq', 'categoria': 'Categoria'}), width='stretch', hide_index=True)
    botao_relatorio("rel_mdi", "relatorio_calendario_mdi", "Calendário MDI — Relatório",
        [f"{mes}: {len(cal[mes])} pagamentos | TOP {tops[MESES_ANO.index(mes)] or '-'}" for mes in MESES_ANO])

with aba3:
    st.subheader('CARTEIRA "RENDA TODO MÊS" — Top 3 por mês')
    medias = []; lin_r = []
    for mes in MESES_ANO:
        lista = cal[mes][:3]
        if not lista: continue
        medias.append(sum(e['dy_projetivo'] for e in lista) / len(lista))
        lin_r.append(f"{mes}: " + ", ".join(f"{e['ticker']} ({e['dy_projetivo']:.1f}%)" for e in lista))
        with st.expander(f"{mes} — Top {len(lista)} | DY médio: {medias[-1]:.2f}%"):
            st.dataframe(pd.DataFrame(lista)[['ticker', 'empresa', 'dy_projetivo', 'dpa_projetivo', 'freq_label']]
                .rename(columns={'ticker': 'Ticker', 'empresa': 'Empresa', 'dy_projetivo': 'DY %', 'dpa_projetivo': 'DPA proj', 'freq_label': 'Freq'}), width='stretch', hide_index=True)
    if medias: st.success(f"🎯 DY MÉDIO DA CARTEIRA: {sum(medias) / len(medias):.2f}%")
    botao_relatorio("rel_renda", "relatorio_renda_todo_mes", "Renda Todo Mês — Relatório", lin_r)

with aba4:
    if btn_analisar and ticker_input:
        local = EMPRESAS_DICT.get(ticker_input)
        mk = local['mercado'] if local else ("BR" if any(c.isdigit() for c in ticker_input) else "US")
        sigla = sigla_busca_yfinance(ticker_input, mk)
        
        cache_key = f"raiox_{sigla}"
        if cache_key not in st.session_state:
            with st.spinner(f"Processando {sigla}..."):
                tb, a = buscar_dados_ticker(sigla, capital, qtd, capital * RISCO_PCT_PADRAO, meta)
            st.session_state[cache_key] = (tb, a)
        else:
            tb, a = st.session_state[cache_key]

        if a:
            st.subheader(f"{a['ticker']} — {a['moeda']}{a['preco']:.2f} | {a['ver_dt']}")
            st.dataframe(pd.DataFrame([tb]), width='stretch', hide_index=True)
            
            vered = "AGUARDAR / HOLD"
            
            if not a['is_future']:
                c1, c2 = st.columns(2)
                with c1:
                    with st.expander("RADAR DE VOLATILIDADE", expanded=True): 
                        st.markdown(md_radar(a))
                    with st.expander("ESTRATÉGIA DE COMPRA ESCALONADA", expanded=True): 
                        st.markdown(md_estrategia(a))
                    with st.expander("ASSIMETRIA BEAR & BULL", expanded=True):
                        bear_bull_result = md_bear_bull(a)
                        if bear_bull_result:
                            txt, vered = bear_bull_result
                            st.markdown(txt)
                with c2:
                    sm = md_simulador(a, meta)
                    if sm:
                        with st.expander("SIMULADOR DE RENDA PASSIVA", expanded=True): 
                            st.markdown(sm)
                    with st.expander("PARECER CNPI/CFA + RECOMENDAÇÃO", expanded=True): 
                        st.markdown(md_parecer_recomendacao(a, vered))
                    
                    cc = covered_call_sugerida(sigla, a['preco'])
                    if not cc: 
                        cc = covered_call_simulada(sigla, a['preco'], a['vol_1y'] if a['vol_1y'] > 0 else 25.0)
                    
                    if cc:
                        with st.expander("COVERED CALL SUGERIDA (Renda Extra)", expanded=True):
                            aviso = "- ⚠️ Sem cadeia real no Yahoo — prêmio **estimado via Black-Scholes** com HV.\n" if cc.get('sim') else ""
                            st.markdown(aviso + f"- Vencimento: **{cc['venc']}** ({cc['dte']} dias)\n"
                                f"- Strike OTM: **{a['moeda']}{cc['strike']:.2f}**\n"
                                f"- Prêmio: **{a['moeda']}{cc['premio']:.2f}** ({cc['rend_pct']:.2f}%)\n"
                                f"- Renda anualizada do prêmio: **{cc['rend_ano']:.2f}%**\n"
                                f"- **DY AJUSTADO** (DY líq + prêmio): **{a['dys']['proj_liq'] + cc['rend_ano']:.2f}%**")
            
            st.markdown("---")
            
            f1 = graf_preco_tetos(a)
            if f1: st.plotly_chart(f1, width='stretch')
            f2 = graf_dpa_anual(a)
            if f2: st.plotly_chart(f2, width='stretch')
            
            g1, g2 = st.columns(2)
            with g1:
                f3 = graf_macro(a)
                if f3: st.plotly_chart(f3, width='stretch')
                f4 = graf_volatilidade(a)
                if f4: st.plotly_chart(f4, width='stretch')
            with g2:
                f5 = graf_qualidade(a)
                if f5: st.plotly_chart(f5, width='stretch')
                f6 = graf_fundamentos(a)
                if f6: st.plotly_chart(f6, width='stretch')
            
            f8 = graf_simulacao(a, meta)
            if f8: st.plotly_chart(f8, width='stretch')
            
            out = io.BytesIO()
            try:
                with pd.ExcelWriter(out, engine='openpyxl') as w:
                    pd.DataFrame([tb]).T.to_excel(w, sheet_name="KPIs", header=False)
                    
                    txt_radar = (md_radar(a) or "")
                    txt_estrat = (md_estrategia(a) or "")
                    txt_bear_bull = (md_bear_bull(a)[0] if md_bear_bull(a) else "")
                    txt_parecer = (md_parecer_recomendacao(a, vered) or "")
                    
                    relatorio_linhas = [f"{a['ticker']} — Relatório Fundamentalista"] + \
                                       txt_radar.splitlines() + \
                                       txt_estrat.splitlines() + \
                                       txt_bear_bull.splitlines() + \
                                       txt_parecer.splitlines()
                                       
                    pd.DataFrame({"Relatorio": relatorio_linhas}).to_excel(w, sheet_name="Analise", index=False)
                
                st.download_button(
                    "📊 Baixar Excel (.xlsx)",
                    out.getvalue(),
                    f"Relatorio_{a['ticker']}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="xl_raiox"
                )
            except Exception as e:
                st.error(f"Erro ao gerar relatório Excel: {e}")
                
        else: 
            st.error(f"❌ Não foi possível carregar {sigla}. Verifique se o ticker está correto.")
            
    else: 
        st.info("👈 Digite um ticker na barra lateral e clique em 'Analisar Ativo'.")

with aba5:
    st.subheader("CENTRAL DE OPÇÕES")
    tick_op = st.text_input("Ticker para opções", value=ticker_input if ticker_input else "AAPL").upper()
    sigla_op = sigla_busca_yfinance(tick_op, "BR" if any(c.isdigit() for c in tick_op) else "US")
    with st.spinner("Carregando opções..."):
        vencs = buscar_cadeia_opcoes(sigla_op)
        spot = spot_atual(sigla_op)
        ivm = metricas_iv(sigla_op)
    if not spot: st.info("❌ Não foi possível obter o preço deste ticker.")
    else:
        r_base = 0.105 if sigla_op.endswith(".SA") else 0.045
        vol_base = (ivm['hv30'] if ivm and ivm['hv30'] > 0 else 25.0)
        modo_sim = not vencs
        lista_venc = vencs if vencs else ["Simulado 30d (Black-Scholes)"]
        if ivm:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Preço à vista", f"{spot:.2f}")
            m2.metric("IV ATM", f"{ivm['iv_atm']:.1f}%" if ivm['iv_atm'] else f"~{vol_base:.1f}% (HV)")
            m3.metric("IV Rank", f"{ivm['iv_rank']:.0f}/100" if ivm['iv_rank'] is not None else "N/D")
            m4.metric("IV Percentil", f"{ivm['iv_pct']:.0f}%" if ivm['iv_pct'] is not None else "N/D")
            m5.metric("HV 30d", f"{ivm['hv30']:.1f}%")
            if ivm['iv_rank'] is not None:
                st.caption(f"HV 52w: mín {ivm['hv_min']:.1f}% | máx {ivm['hv_max']:.1f}% → "
                    f"{'opções CARAS (viés vendedor)' if ivm['iv_rank'] >= 50 else 'opções BARATAS (viés comprador)'}")
            else: st.caption(f"HV 52w: mín {ivm['hv_min']:.1f}% | máx {ivm['hv_max']:.1f}%")
        venc = st.selectbox("Vencimento", lista_venc)
        if modo_sim:
            st.warning("⚠️ O Yahoo Finance não fornece cadeia real de opções para este ticker. Exibindo cadeia **SIMULADA** via Black-Scholes com HV30 + smile de volatilidade.")
            calls, puts = chain_sintetica(spot, vol_base, r_base)
        else: calls, puts = buscar_chain_data(sigla_op, venc)
        if calls is None or calls.empty: st.info("Cadeia vazia para este vencimento.")
        else:
            lo, hi = spot * 0.9, spot * 1.1
            cf = calls[(calls["strike"] >= lo) & (calls["strike"] <= hi)]
            pf = puts[(puts["strike"] >= lo) & (puts["strike"] <= hi)]
            cols_op = ["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility", "inTheMoney"]
            cA, cB = st.columns(2)
            cA.markdown("**CALLS (±10% do preço)**")
            cA.dataframe(cf[cols_op] if not cf.empty else cf, width='stretch', hide_index=True)
            cB.markdown("**PUTS (±10% do preço)**")
            cB.dataframe(pf[cols_op] if not pf.empty else pf, width='stretch', hide_index=True)
            st.markdown("---")
            st.subheader("Calculadora Black-Scholes")
            gA, gB, gC = st.columns(3)
            tipo_sel = gA.selectbox("Tipo", ["call", "put"])
            df_sel = calls if tipo_sel == "call" else puts
            strikes_sel = sorted([float(k) for k in df_sel["strike"].unique()])
            Ksel = gB.selectbox("Strike", strikes_sel, index=min(range(len(strikes_sel)), key=lambda i: abs(strikes_sel[i] - spot)))
            row_sel = df_sel[df_sel["strike"] == Ksel]
            iv_sel = float(row_sel.iloc[0]["impliedVolatility"]) if not row_sel.empty else vol_base / 100
            T_sel = max((pd.Timestamp(venc) - pd.Timestamp.now()).days, 0) / 365 if not modo_sim else 30 / 365
            teor = black_scholes(spot, Ksel, T_sel, r_base, iv_sel, tipo_sel)
            merc = _prem(df_sel, Ksel)
            gC.metric("Preço teórico", f"{teor:.2f}", delta=f"mercado: {merc:.2f}")
            greg = gregas_opcao(spot, Ksel, T_sel, r_base, iv_sel, tipo_sel)
            st.markdown(f"- IV usada: **{iv_sel * 100:.1f}%** | DTE: **{int(T_sel * 365)} dias** | r: **{r_base * 100:.1f}%**\n"
                f"- **Delta:** {greg['delta']:.2f} | **Gamma:** {greg['gamma']:.4f} | **Theta/dia:** {greg['theta']:.4f} | "
                f"**Vega:** {greg['vega']:.4f} | **Rho:** {greg['rho']:.4f}")
            st.markdown("---")
            st.subheader("Estratégias & Payoff")
            nome_est = st.selectbox("Estratégia", ["Covered Call", "Cash-Secured Put", "Trava de Alta (Bull Call Spread)",
                "Trava de Baixa (Bear Put Spread)", "Straddle Comprado", "Iron Condor"])
            legs, desc = montar_estrategia(nome_est, calls, puts, spot)
            if legs:
                figp, strp, valsp = graf_payoff(legs, spot, nome_est)
                st.markdown(f"**{nome_est}** — {desc}")
                st.plotly_chart(figp, width='stretch')
                bes = _breakevens(strp, valsp)
                bp_txt = ", ".join(f"{b:.2f}" for b in bes) if bes else "N/A"
                st.markdown(f"- **Lucro máx (no range):** {valsp.max():.2f}\n- **Prejuízo máx (no range):** {valsp.min():.2f}\n- **Breakevens:** {bp_txt}")
                st.markdown("---")
                st.subheader("MAPA DA ESTRATÉGIA")
                prem_txt = []
                for tipo, lado, K, prem in legs:
                    if tipo != "stock" and prem > 0:
                        prem_txt.append(f"- {'Call' if tipo == 'call' else 'Put'} strike **{K:.2f}** → prêmio **{prem:.2f}** ({'você recebe' if lado < 0 else 'você paga'})")
                if prem_txt: st.markdown("\n".join(prem_txt))
                st.plotly_chart(graf_mapa_estrategia(legs, spot, nome_est), width='stretch')
                botao_relatorio("rel_opc", "relatorio_opcoes", f"Opções {tick_op} — Relatório",
                    [f"Fonte: {'Yahoo' if not modo_sim else 'Simulada'} | Vencimento: {venc} | Spot {spot:.2f}",
                     f"Estratégia: {nome_est} | Lucro máx {valsp.max():.2f} | Prejuízo máx {valsp.min():.2f} | BE {bp_txt}"] + prem_txt)

with aba6:
    st.subheader("MINHA CARTEIRA")
    st.caption("Adicione posições (ticker + quantidade) e calcule valor atual, renda e calendário com dados ao vivo.")
    ca, cb, cc = st.columns([3, 1, 1])
    novo_tk = ca.text_input("Ticker", placeholder="TAEE11")
    novo_qt = cb.number_input("Quantidade", min_value=1, step=1, value=100)
    if cc.button("＋ Adicionar posição"):
        tk = novo_tk.strip().upper()
        if tk:
            st.session_state.setdefault('carteira_pos', [])
            st.session_state['carteira_pos'].append((tk, int(novo_qt)))
    pos = st.session_state.get('carteira_pos', [])
    if pos:
        st.markdown("**Posições:** " + " • ".join(f"{t} ×{q}" for t, q in pos))
        c1, c2 = st.columns(2)
        calc = c1.button("Calcular carteira", type="primary", key="btn_calc_cart")
        limpar = c2.button("Limpar posições", key="btn_limpa_cart")
        if limpar:
            st.session_state['carteira_pos'] = []; st.session_state.pop('carteira_calc', None); st.rerun()
        if calc: st.session_state['carteira_calc'] = True
        if st.session_state.get('carteira_calc') and pos:
            rows = []
            for tk, q in pos:
                mk = "BR" if (any(c.isdigit() for c in tk) or tk.endswith('.SA')) else "US"
                d = None
                try:
                    h = buscar_dados_inteligente(sigla_busca_yfinance(tk, mk), periodo="1y", intervalo="1d")
                    if h is not None and not h.empty:
                        spot = float(h['Close'].iloc[-1])
                        asset_temp = yf.Ticker(sigla_busca_yfinance(tk, mk))
                        divs = asset_temp.dividends
                        if divs is None: divs = pd.Series(dtype=float)
                        if not divs.empty and getattr(divs.index, 'tz', None) is not None:
                            divs = divs.copy(); divs.index = divs.index.tz_convert('UTC').tz_localize(None)
                        ttm = float(divs[divs.index >= pd.Timestamp.now() - pd.DateOffset(years=1)].sum())
                        liq = ttm * (1 - IR_JCP_BR * PCT_JCP_ESTIMADO) if mk == "BR" else ttm * (1 - IR_RETIDO_EUA)
                        meses = divs.index.month.value_counts().head(4).sort_index().index.tolist() if not divs.empty else []
                        d = {'spot': spot, 'liq': liq, 'meses': meses}
                except Exception: d = None
                if d and q > 0: rows.append({'tk': tk, 'q': q, 'd': d})
            if rows:
                tot_val = 0.0; tot_renda = 0.0; cal_mes = {i: 0.0 for i in range(1, 13)}; tbl = []; lin_c = []
                for r in rows:
                    v = r['q'] * r['d']['spot']; renda = r['q'] * r['d']['liq']
                    tot_val += v; tot_renda += renda
                    nm = len(r['d']['meses'])
                    for m in r['d']['meses']: cal_mes[m] += renda / nm if nm > 0 else 0
                    tbl.append({'Ticker': r['tk'], 'Qtd': int(r['q']), 'Preço': round(r['d']['spot'], 2), 'Valor atual': round(v, 2), 'Renda/ano': round(renda, 2), 'DY liq %': round(renda / v * 100, 2) if v > 0 else 0.0})
                    lin_c.append(f"{r['tk']}: {int(r['q'])} ações | valor {v:,.2f} | renda/ano {renda:,.2f}")
                st.dataframe(pd.DataFrame(tbl), width='stretch', hide_index=True)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Valor atual", f"R$ {tot_val:,.0f}"); m2.metric("Renda anual", f"R$ {tot_renda:,.0f}")
                m3.metric("Renda mensal", f"R$ {tot_renda / 12:,.0f}"); m4.metric("Meta atingida", f"{(tot_renda / 12) / meta * 100:.0f}%" if meta > 0 else "N/D")
                figc = go.Figure(go.Bar(x=MESES_ANO, y=[cal_mes[i] for i in range(1, 13)], marker_color='teal',
                    text=[f"{cal_mes[i]:,.0f}" for i in range(1, 13)], textposition='outside'))
                figc.update_layout(height=340, template='plotly_white', title=dict(text="<b>Seu calendário de dividendos (R$/mês)</b>", x=0.5))
                st.plotly_chart(figc, width='stretch')
                lin_c.append(f"TOTAL: valor {tot_val:,.2f} | renda/ano {tot_renda:,.2f} | renda/mês {tot_renda / 12:,.2f} | meta {(tot_renda / 12) / meta * 100:.0f}%")
                botao_relatorio("rel_cart", "relatorio_minha_carteira", "Minha Carteira — Relatório", lin_c, pd.DataFrame(tbl))
            else: st.warning("Nenhuma posição válida.")
    else: st.info("Nenhuma posição adicionada ainda.")

with aba7:
    st.subheader("COMPARADOR DE ATIVOS")
    sel = st.multiselect("Escolha até 3 tickers", [e['ticker'] for e in EMPRESAS_LISTA_TODAS], default=['TAEE11', 'O', 'AAPL'], max_selections=3)
    if sel:
        comps = []
        for tk in sel:
            local = EMPRESAS_DICT.get(tk)
            mk = local['mercado'] if local else ("BR" if any(c.isdigit() for c in tk) else "US")
            tbx, ax = buscar_dados_ticker(sigla_busca_yfinance(tk, mk), capital, qtd, capital * RISCO_PCT_PADRAO, meta)
            if ax: comps.append(ax)
        if comps:
            dfc = pd.DataFrame([{'Ticker': a['ticker'], 'DY liq %': round(a['dys']['proj_liq'], 2),
                'Margem teto %': round((a['tetos']['medio_4y'] - a['preco']) / a['preco'] * 100, 1) if a['tetos']['medio_4y'] > 0 else 0.0,
                'ROE %': round(a['roe'], 1), 'Vol 1y %': round(a['vol_1y'], 1)} for a in comps])
            st.dataframe(dfc, width='stretch', hide_index=True)
            figx = go.Figure()
            for col in ['DY liq %', 'Margem teto %', 'ROE %', 'Vol 1y %']:
                figx.add_trace(go.Bar(name=col, x=dfc['Ticker'], y=dfc[col]))
            figx.update_layout(height=420, template='plotly_white', barmode='group', title=dict(text="<b>Comparativo fundamentalista</b>", x=0.5))
            st.plotly_chart(figx, width='stretch')
            botao_relatorio("rel_comp", "relatorio_comparador", "Comparador — Relatório",
                [f"{a['ticker']}: DY liq {a['dys']['proj_liq']:.2f}% | margem teto {((a['tetos']['medio_4y'] - a['preco']) / a['preco'] * 100) if a['tetos']['medio_4y'] > 0 else 0:.1f}% | ROE {a['roe']:.1f}% | vol {a['vol_1y']:.1f}%" for a in comps], dfc)
        else: st.warning("Não foi possível carregar os tickers selecionados.")

with aba8:
    st.subheader("⚡ ANÁLISE DE DAY TRADE")
    st.caption("Indicadores técnicos completos para operações intraday (1h) com gestão de risco automática")
    tick_dt = st.text_input("Ticker para Day Trade", value=ticker_input if ticker_input else "PETR4").upper()
    sigla_dt = sigla_busca_yfinance(tick_dt, "BR" if any(c.isdigit() for c in tick_dt) else "US")
    if st.button("🔍 Carregar Análise Day Trade", type="primary", key="btn_daytrade"):
        with st.spinner(f"Carregando dados de {sigla_dt}..."):
            render_aba_daytrade(sigla_dt, capital, risco_pct)

with aba9:
    st.subheader("💰 PAYOUT & DPA — Teto Bazin (🇷 6% | 🇺 5%) + Mínimas Anuais")
    st.caption("Preço atual vs Teto Bazin • Mínimas: 52w + 4/6 anos • ROE + Payout + DY comparativos")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        filtro_premium = st.checkbox("🏆 Só PREMIUM (ROE≥12% + payout≤70%)", value=False)
    with col2:
        so_teto = st.checkbox("✅ Só ABAIXO do Teto Bazin", value=True)
    with col3:
        roe_min = st.slider("ROE mínimo (%)", 0, 20, 5)
    
    mercado_payout = st.radio("Mercado:", ["Todos", "🇧🇷 Brasil (B3)", "🇺🇸 EUA"], horizontal=True)
    universo = st.radio("Universo:", ["Top 20 Setoriais", "Garimpo de Mínimas", "Lista personalizada", "Base completa"], horizontal=True)
    lista_custom = st.text_input("Tickers (vírgula)", "TAEE11,BBSE3,ITSA4,O,AAPL,JNJ") if universo == "Lista personalizada" else ""
    
    if st.button("🔎 Analisar", type="primary"):
        if mercado_payout == "🇧🇷 Brasil (B3)":
            pares = [(sigla_busca_yfinance(e["ticker"], "BR"), "BR", e["ticker"]) for e in EMPRESAS_LISTA_TODAS if e["mercado"] == "BR"]
        elif mercado_payout == "🇺 EUA":
            pares = [(sigla_busca_yfinance(e["ticker"], "US"), "US", e["ticker"]) for e in EMPRESAS_LISTA_TODAS if e["mercado"] == "US"]
        else:
            pares = [(sigla_busca_yfinance(e["ticker"], e["mercado"]), e["mercado"], e["ticker"]) for e in EMPRESAS_LISTA_TODAS]
        
        if universo == "Top 20 Setoriais":
            setores_prioritarios = ["BANCO", "ENERGIA", "UTIL", "SEGURO", "TELECOM"]
            pares_filtrados = [(s, m, t) for s, m, t in pares if any(setor in EMPRESAS_DICT.get(t, {}).get("categoria", "").upper() for setor in setores_prioritarios)]
            pares = pares_filtrados[:20]
        elif universo == "Garimpo de Mínimas":
            pares = [(sigla_busca_yfinance(r["Ticker"], r["Mercado"]), r["Mercado"], r["Ticker"]) for r in st.session_state.get("garimpo", [])]
        elif universo == "Lista personalizada":
            pares = []
            for t in [x.strip().upper() for x in lista_custom.split(",") if x.strip()]:
                mk = "BR" if any(c.isdigit() for c in t) else "US"
                pares.append((sigla_busca_yfinance(t, mk), mk, t))
        
        if not pares:
            st.warning("Universo vazio.")
        else:
            prog = st.progress(0.0)
            rows = []
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = {ex.submit(analisar_payout_dpa, s, m): (s, m, t) for s, m, t in pares}
                done = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    if res:
                        res["ticker"] = futs[fut][2]
                        for a, v in res["mins_anuais"].items():
                            res[f"min_{a}"] = v
                        rows.append(res)
                    done += 1
                    prog.progress(done / len(futs))
            
            if rows:
                for r_ in rows:
                    r_["score"] = score_payout(r_)
                    r_["veredito"] = veredito_payout(r_)
                
                dfp = pd.DataFrame(rows).sort_values("score", ascending=False)
                st.session_state["payout_analise"] = dfp
                st.session_state["anos_min"] = sorted({a for r_ in rows for a in r_["mins_anuais"]})[-6:]
            else:
                st.error("Sem dados válidos.")
    
    if "payout_analise" in st.session_state:
        dfp = st.session_state["payout_analise"].copy()
        anos = st.session_state.get("anos_min", [])
        
        if filtro_premium:
            dfp = dfp[(dfp["roe"] >= ROE_MIN_PREMIUM) & ((dfp["payout_atual"] <= PAYOUT_MAX_PREMIUM) | dfp["payout_atual"].isna())]
        elif roe_min > 0:
            dfp = dfp[dfp["roe"] >= roe_min]
        
        if so_teto:
            dfp = dfp[dfp["abaixo_teto"] == True]
        
        if dfp.empty:
            st.warning("️ Nenhuma empresa passa nos filtros. Tente reduzir o ROE mínimo ou desmarcar filtros.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Abaixo do Teto Bazin", f"{int(dfp['abaixo_teto'].sum())} de {len(dfp)}")
            
            if not dfp["margem_teto_proj"].dropna().empty:
                bm = dfp.loc[dfp["margem_teto_proj"].idxmax()]
                c2.metric("🏆 Maior margem ao teto", f"{bm['margem_teto_proj']:+.1f}%", bm["ticker"])
            
            bp = dfp[(dfp["payout_atual"].notna()) & (dfp["payout_atual"] <= PAYOUT_MAX_PREMIUM)]
            if not bp.empty:
                b = bp.loc[bp["payout_atual"].idxmax()]
                c3.metric("🏆 Melhor payout ≤70%", f"{b['payout_atual']:.1f}%", b["ticker"])
            
            if not dfp["roe"].dropna().empty:
                br = dfp.loc[dfp["roe"].idxmax()]
                c4.metric("🏆 Maior ROE", f"{br['roe']:.1f}%", br["ticker"])
            
            disp = dfp.copy()
            disp["moeda"] = disp["mercado"].map({"BR": "R$", "US": "$"})
            
            money = ["dpa_este_ano", "dpa_4y", "dpa_proj", "teto_4y", "teto_proj", "min_52w", "preco"] + [f"min_{a}" for a in anos]
            for c in money:
                if c in disp.columns:
                    disp[c] = [f"{m}{v:.2f}" if pd.notna(v) else "—" for m, v in zip(disp["moeda"], disp[c])]
            
            cols = ["ticker", "roe", "payout_atual", "payout_4y", "dpa_este_ano", "dpa_4y", "dpa_proj", "teto_4y", "teto_proj", "margem_teto_proj", "min_52w"] + [f"min_{a}" for a in anos] + ["preco", "dy_proj", "score", "veredito"]
            
            def bg_payout(v):
                if v is None or (isinstance(v, float) and pd.isna(v)): return ""
                try:
                    num = float(str(v).replace('%', '').replace('⚠️', '').replace('🚨', '').strip())
                    return "background-color:#ffcccc" if num > 100 else "background-color:#ffe0b3" if num > 90 else "background-color:#ccffcc" if num <= PAYOUT_MAX_PREMIUM else ""
                except: return ""
            
            def bg_roe(v):
                if v is None or (isinstance(v, float) and pd.isna(v)): return ""
                try:
                    num = float(str(v).replace('%', '').strip())
                    return "background-color:#90EE90" if num >= 15 else "background-color:#ccffcc" if num >= ROE_MIN_PREMIUM else "background-color:#ffe0b3" if num < 8 else ""
                except: return ""
            
            sty = (disp[cols].style
                   .format({"roe": "{:.1f}%", "payout_atual": "{:.1f}%", "payout_4y": "{:.1f}%", "margem_teto_proj": "{:+.1f}%", "dy_proj": "{:.2f}%", "score": "{:.0f}"})
                   .map(bg_payout, subset=["payout_atual", "payout_4y"])
                   .map(bg_roe, subset=["roe"]))
            
            st.dataframe(sty, width="stretch", hide_index=True)
            st.caption("🟩 margem + = preço ABAIXO do teto | 🟥 margem − = acima do teto")
            
            top = dfp.head(20)
            g1, g2 = st.columns(2)
            with g1:
                fig = go.Figure()
                fig.add_trace(go.Bar(name="Preço atual", x=top["ticker"], y=top["preco"], marker_color="royalblue"))
                fig.add_trace(go.Bar(name="Teto Bazin (proj)", x=top["ticker"], y=top["teto_proj"], marker_color="seagreen"))
                fig.update_layout(barmode="group", template="plotly_white", height=420, title=dict(text="<b>Preço atual vs Teto Bazin (Top 20)</b>", x=0.5))
                st.plotly_chart(fig, use_container_width=True)
            
            with g2:
                cores = ["seagreen" if v >= 0 else "crimson" for v in top["margem_teto_proj"]]
                fig = go.Figure(go.Bar(x=top["ticker"], y=top["margem_teto_proj"], marker_color=cores, text=[f"{v:+.0f}%" for v in top["margem_teto_proj"]], textposition="outside"))
                fig.add_hline(y=0, line_color="black")
                fig.update_layout(template="plotly_white", height=420, title=dict(text="<b>Margem até o Teto Bazin (%)</b>", x=0.5))
                st.plotly_chart(fig, use_container_width=True)
            
            z = [[r_["mins_anuais"].get(a) for a in anos] for _, r_ in top.iterrows()]
            fig = go.Figure(go.Heatmap(x=anos, y=top["ticker"], z=z, texttemplate="%{z:.2f}", textfont={"size": 10}, colorscale="RdYlGn_r"))
            fig.update_layout(template="plotly_white", height=420, title=dict(text="<b>Mínimas anuais (últimos 4-6 anos)</b>", x=0.5))
            st.plotly_chart(fig, use_container_width=True)
            
            botao_relatorio("rel_payout", "relatorio_payout_dpa", "Payout & DPA & Teto Bazin — Relatório",
                          [f"{r_['ticker']}: ROE {r_['roe']:.1f}% | payout {r_['payout_atual']:.1f}% | margem teto {r_['margem_teto_proj']:+.1f}%" for _, r_ in dfp.iterrows()], dfp)

with aba10:
    st.subheader("🤖 Motor de Machine Learning — Treinamento ao Vivo")
    st.caption("Treina Random Forest com dados reais do Yahoo Finance. Re-treina automaticamente a cada 4h.")
    
    if not HAS_ML:
        st.warning("️ Módulo `motor_ml` não encontrado. Verifique se o arquivo `motor_ml.py` existe.")
    else:
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            tk_ml = st.text_input("Ticker ML", value=ticker_input if ticker_input else "NVO").upper()
        with col2:
            horizon = st.selectbox("Horizonte", [1, 2, 4, 8, 24], index=2, format_func=lambda x: f"{x}h")
        with col3:
            auto_train = st.checkbox("Auto-retrain", value=True)
        
        if st.button("🚀 Treinar/Atualizar Modelo", type="primary"):
            with st.spinner(f"Treinando modelo para {tk_ml}..."):
                ml = ClassificadorDeMercado(tk_ml, horizonte_dias=horizon)
                ok, meta = ml.treinar(forcar_retreino=True)
                if ok:
                    st.success(f"✅ Treinado! Acurácia: {meta['acuracia']:.1%} | Amostras: {meta['amostras']}")
                    st.session_state[f'ml_{tk_ml}'] = ml
                else:
                    st.error(f"❌ {meta}")
        
        if st.button("🔮 Prever Agora"):
            ml = st.session_state.get(f'ml_{tk_ml}')
            if not ml:
                ml = ClassificadorDeMercado(tk_ml, horizonte_dias=horizon)
            
            if auto_train:
                ml.retrain_if_needed(max_age_hours=4)
            
            with st.spinner("Calculando predição..."):
                pred = ml.prever()
                regime = ml.detectar_regime()
            
            if pred and "erro" not in pred:
                st.markdown("---")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Direção Prevista", pred['sinal'].split()[0])
                m2.metric("P(Alta)", f"{pred['probabilidade_alta']:.1%}")
                m3.metric("P(Baixa)", f"{pred['probabilidade_baixa']:.1%}")
                m4.metric("Confiança", f"{pred['confianca']:.1%}")
                
                signal_color = {"COMPRA": "", "VENDA": "🔴", "NEUTRO": "⚪"}
                st.markdown(f"### SINAL: {signal_color.get(pred['sinal'].split()[0], '')} **{pred['sinal']}**")
                
                st.markdown("**Regime de Mercado Atual:**")
                st.markdown(f"- Regime: **{regime['regime']}**")
                st.markdown(f"- Retorno 20d: **{regime['retorno_20d']:+.2f}%**")
                st.markdown(f"- Preço atual: **{regime['preco_atual']:.2f}**")
                st.markdown(f"- SMA50: **{regime['sma_50']:.2f}** | SMA200: **{regime['sma_200']:.2f}**")
            else:
                st.error(pred.get('erro', 'Erro desconhecido'))import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import math, logging, warnings, io, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations

try:
    from data_sources import buscar_dados_inteligente, buscar_info_ativo
except ImportError:
    st.error("⚠️ Arquivo 'data_sources.py' não encontrado. Crie-o na mesma pasta.")

st.set_page_config(page_title="Analisador Fundamentalista", layout="wide", page_icon="📊")
logging.getLogger('yfinance').setLevel(logging.CRITICAL)
logging.getLogger('peewee').setLevel(logging.CRITICAL)
warnings.filterwarnings('ignore')

DY_BAZIN_BR = 0.06; DY_BAZIN_US = 0.05
DY_MIN_BR = 0.06; DY_MIN_US = 0.04; GRAHAM_FACTOR = 22.5; JANELA_DPA_MEDIO_PAINEL = 4
APLICAR_IR_JCP = True; PCT_JCP_ESTIMADO = 0.13; ROE_MIN_SUSTENTAVEL = 12.0
ROE_MIN_PREMIUM = 12.0; PAYOUT_MAX_PREMIUM = 70.0
PAYOUT_MAX_BR = 100.0; PAYOUT_MAX_US = 75.0; RISCO_PCT_PADRAO = 0.01
DY_MAX_SANIDADE = 25.0; CHOWDER_DEFENSIVE = 12.0; CAGR_MAXIMO = 25.0
IR_RETIDO_EUA = 0.30; IR_JCP_BR = 0.15; REINVESTIMENTO_DRIP = True

MESES_ANO = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
CICLOS_EUA = {"M": MESES_ANO, "T1": ["Jan", "Abr", "Jul", "Out"], "T2": ["Fev", "Mai", "Ago", "Nov"], "T3": ["Mar", "Jun", "Set", "Dez"]}
FREQ_BR_DIVISOR = {"M": 12, "B": 6, "T": 4, "S": 2, "A": 1}
FREQ_EUA_DIVISOR = {"M": 12, "T1": 4, "T2": 4, "T3": 4}
ESPECIFICACOES_FUTUROS = {"ES=F": {"multiplier": 50, "margin": 12320}, "MES=F": {"multiplier": 5, "margin": 1232},
"NQ=F": {"multiplier": 20, "margin": 17600}, "MNQ=F": {"multiplier": 2, "margin": 1760},
"CL=F": {"multiplier": 1000, "margin": 6600}, "GC=F": {"multiplier": 100, "margin": 11000}}

_BASE_RAW_BR = """
TIMS3;TIM;18.74;37.41;2.245;11.66;Set;T;TELECOM
LEVE3;METAL LEVE;32.41;59.85;3.591;11.10;Nov;S;IND
BBSE3;BBSEGURIDADE;41.76;67.37;4.0423;9.78;Ago;S;SEGURO
WIZC3;WIZ S.A.;8.22;13.25;0.7952;9.67;Abr;S;SEGURO
BRAP3;BRADESPAR;18.90;29.10;1.7463;9.34;Out;S;FIN
ABCB4;ABC BRASIL;23.93;36.76;2.2061;9.17;Dez;S;BANCO
BBDC3;BRADESCO;15.91;22.35;1.341;8.31;Set;M;BANCO
TAEE3;TAESA;13.10;17.83;1.07;8.16;Ago;T;ENERGIA
VIVT3;TELEF BRASIL;31.66;43.84;2.6304;8.13;Ago;T;TELECOM
BRAP4;BRADESPAR;21.99;29.10;1.7463;8.08;Out;S;FIN
TAEE11;TAESA;39.90;53.69;3.2217;8.06;Ago;T;ENERGIA
BBDC4;BRADESCO;18.22;24.83;1.49;8.02;Set;M;BANCO
TAEE4;TAESA;13.44;17.83;1.07;7.98;Ago;T;ENERGIA
BRSR6;BANRISUL;14.15;18.54;1.1129;7.92;Set;M;BANCO
CPFE3;CPFL ENERGIA;46.41;59.23;3.5541;7.73;Ago;T;ENERGIA
ITSA3;ITAUSA;13.75;17.85;1.0715;7.69;Ago;T;FIN
ITSA4;ITAUSA;13.73;17.85;1.0715;7.69;Ago;T;FIN
CMIG4;CEMIG;11.22;14.31;0.859;7.62;Set;T;ENERGIA
B3SA3;B3;15.66;19.42;1.1653;7.45;Set;T;FIN
CXSE3;CAIXA SEGURI;19.69;23.74;1.4244;7.16;Ago;T;SEGURO
SANB3;SANTANDER BR;14.50;16.83;1.01;7.10;Out;M;BANCO
SANB4;SANTANDER BR;14.55;16.83;1.01;7.07;Out;M;BANCO
BRSR5;BANRISUL;18.00;18.54;1.1129;6.98;Set;M;BANCO
SANB11;SANTANDER BR;29.15;33.50;2.01;6.97;Out;M;BANCO
VALE3;VALE;76.34;84.93;5.0962;6.82;Nov;S;MAT
ITUB4;ITAUUNIBANCO;42.21;48.08;2.885;6.70;Ago;M;BANCO
ISAE4;ISA ENERGIA BRASIL;26.63;29.83;1.79;6.65;Dez;T;ENERGIA
ODPV3;ODONTOPREV;15.02;16.31;0.9789;6.51;Ago;S;SAUDE
ITUB3;ITAUUNIBANCO;44.89;48.54;2.9125;6.39;Ago;M;BANCO
BRSR3;BANRISUL;17.76;18.54;1.1129;6.19;Set;M;BANCO
PSSA3;PORTO SEGURO;54.34;54.51;3.2709;6.05;Set;S;SEGURO
ISAE3;ISA ENERGIA BRASIL;30.80;29.41;1.765;5.76;Dez;T;ENERGIA
BMEB3;MERC BRASIL;50.90;47.41;2.845;5.75;Dez;S;BANCO
ABEV3;AMBEV;15.91;15.19;0.9119;5.75;Dez;S;CONS
HYPE3;HYPERA;21.51;19.97;1.1985;5.56;Set;S;SAUDE
FLRY3;FLEURY;17.44;15.97;0.9582;5.53;Ago;S;SAUDE
KLBN4;KLABIN S/A;3.62;3.33;0.2;5.51;Ago;T;MAT
CPLE3;COPEL;14.92;13.60;0.816;5.48;Set;T;ENERGIA
KLBN11;KLABIN S/A;18.13;16.66;1.0;5.47;Ago;T;MAT
KLBN3;KLABIN S/A;3.64;3.33;0.2;5.42;Ago;T;MAT
CMIG3;CEMIG;16.36;13.43;0.8062;4.94;Set;T;ENERGIA
VBBR3;VIBRA ENERGIA;35.32;26.59;1.5957;4.41;Set;S;ENERGIA
EGIE3;ENGIE BRASIL;30.12;21.50;1.29;4.28;Ago;S;ENERGIA
BBAS3;BRASIL;21.02;14.79;0.8878;4.17;Ago;B;BANCO
ALUP4;ALUPAR;10.53;7.33;0.44;4.16;Ago;T;ENERGIA
ALUP11;ALUPAR;32.57;22.00;1.32;4.05;Ago;T;ENERGIA
SLCE3;SLC AGRICOLA;13.46;8.91;0.535;4.00;Dez;S;CONS
UGPA3;ULTRAPAR;32.71;21.50;1.29;3.89;Ago;S;ENERGIA
ALUP3;ALUPAR;11.46;7.33;0.44;3.79;Ago;T;ENERGIA
SAPR4;SANEPAR;6.94;4.00;0.24;3.44;Dez;T;UTIL
SBSP3;SABESP;27.96;15.24;0.9147;3.34;Abr;S;UTIL
SAPR11;SANEPAR;35.29;19.83;1.1903;3.33;Dez;T;UTIL
CSMG3;COPASA;63.78;33.76;2.0257;3.15;Set;T;UTIL
ENGI4;ENERGISA;9.52;4.00;0.24;2.50;Ago;T;ENERGIA
ENGI11;ENERGISA;50.13;20.15;1.2091;2.40;Ago;T;ENERGIA
EQTL3;EQUATORIAL;38.87;8.27;0.4963;1.28;Dez;T;ENERGIA
TUPY3;TUPY;15.69;2.45;0.1475;0.93;Dez;S;IND
"""

_BASE_RAW_US = """
PG;PROCTER & GAMBLE;165.00;200.00;3.76;2.28;T3;KING
JNJ;JOHNSON & JOHNSON;155.00;190.00;4.76;3.07;T3;KING
KO;COCA-COLA CO;62.00;75.00;1.84;2.97;T3;KING
MMM;3M COMPANY;105.00;130.00;4.00;3.81;T2;KING
PEP;PEPSICO INC;175.00;210.00;5.06;2.89;T3;KING
EMR;EMERSON ELECTRIC;110.00;140.00;2.64;2.40;T3;KING
DOV;DOVER CORP;180.00;220.00;2.06;1.14;T3;KING
NWN;NORTHWEST NATURAL;42.00;52.00;2.30;5.48;T3;KING
ABM;ABM INDUSTRIES;52.00;65.00;1.00;1.92;T3;KING
ADP;AUTO DATA PROC;265.00;320.00;5.56;2.10;T3;KING
COLM;COLUMBIA SPORTS;82.00;100.00;1.20;1.46;T3;KING
GWW;WW GRAINGER INC;1050.00;1300.00;7.08;0.67;T3;KING
CL;COLGATE PALMOLVE;92.00;115.00;3.76;4.09;T3;KING
GIS;GENERAL MILLS;70.00;85.00;2.36;3.37;T3;KING
SCL;STEPAN CO;72.00;90.00;1.52;2.11;T3;KING
CINF;CINCINNATI FINL;150.00;185.00;4.92;3.28;T1;KING
TGT;TARGET CORP;145.00;180.00;4.36;3.01;T3;KING
HSY;HERSHEY CO;185.00;230.00;5.14;2.78;T3;KING
TROW;T. ROWE PRICE;115.00;145.00;4.88;4.24;T1;KING
ABBV;ABBVIE INC;175.00;210.00;6.12;3.50;T2;ARISTO
XOM;EXXON MOBIL CORP;115.00;140.00;3.64;3.17;T2;ARISTO
CVX;CHEVRON CORP;155.00;190.00;6.04;3.90;T2;ARISTO
IBM;INTL BUSINESS MACH;220.00;260.00;6.68;3.04;T2;ARISTO
WMT;WALMART INC;85.00;105.00;2.24;2.64;T2;ARISTO
UPS;UNITED PARCEL;130.00;160.00;6.40;4.92;T2;ARISTO
CAT;CATERPILLAR INC;355.00;440.00;5.24;1.48;T2;ARISTO
GD;GENERAL DYNAMICS;310.00;385.00;5.72;1.85;T2;ARISTO
LMT;LOCKHEED MARTIN;510.00;640.00;12.16;2.38;T2;ARISTO
MDT;MEDTRONIC PLC;88.00;110.00;2.64;3.00;T2;ARISTO
TAP;MOLSON COORS BEV;62.00;78.00;1.64;2.65;T2;ARISTO
NUE;NUCOR CORP;185.00;230.00;2.04;1.10;T2;ARISTO
AFL;AFLAC INC;100.00;125.00;1.84;1.84;T2;ARISTO
SYY;SYSCO CORP;78.00;95.00;2.00;2.56;T2;ARISTO
BEN;FRANKLIN RESOURCES;25.00;32.00;1.24;4.96;T2;ARISTO
CAG;CONAGRA BRANDS;28.00;35.00;1.40;5.00;T2;ARISTO
ECL;ECOLAB INC;220.00;270.00;2.56;1.16;T2;ARISTO
KMB;KIMBERLY CLARK;135.00;170.00;4.64;3.44;T2;ARISTO
CLX;CLOROX CO;145.00;180.00;4.68;3.23;T2;ARISTO
SHW;SHERWIN WILLIAMS;350.00;440.00;5.88;1.68;T2;ARISTO
AAPL;APPLE INC;225.00;280.00;0.96;0.43;T1;CHAMP
MSFT;MICROSOFT CORP;435.00;540.00;3.00;0.69;T1;CHAMP
HD;HOME DEPOT INC;395.00;490.00;8.08;2.05;T3;CHAMP
AVGO;BROADCOM INC;165.00;205.00;21.00;12.73;T3;CHAMP
TXN;TEXAS INSTRUMENTS;215.00;270.00;5.08;2.36;T1;CHAMP
BLK;BLACKROCK INC;850.00;1060.00;20.20;2.38;T1;CHAMP
V;VISA INC;275.00;345.00;2.08;0.76;T1;CHAMP
MA;MASTERCARD INC;450.00;560.00;2.20;0.49;T1;CHAMP
COST;COSTCO WHOLESALE;850.00;1060.00;4.36;0.51;T1;CHAMP
LOW;LOWES COMPANIES;260.00;325.00;4.20;1.62;T1;CHAMP
LRCX;LAM RESEARCH CORP;95.00;120.00;7.52;7.92;T1;CHAMP
O;REALTY INCOME;55.00;70.00;3.08;5.60;M;REIT
VICI;VICI PROPERTIES;32.00;40.00;1.64;5.13;T3;REIT
SPG;SIMON PROPERTY GRP;155.00;195.00;7.80;5.03;T3;REIT
PLD;PROLOGIS INC;135.00;170.00;3.56;2.64;T3;REIT
AMT;AMERICAN TOWER;220.00;275.00;6.12;2.78;T3;REIT
PSA;PUBLIC STORAGE;310.00;390.00;11.60;3.74;T3;REIT
CCI;CROWN CASTLE INC;115.00;145.00;4.56;3.97;T3;REIT
EQIX;EQUINIX INC;850.00;1060.00;16.84;1.98;T3;REIT
WELL;WELLTOWER INC;135.00;170.00;3.56;2.64;T3;REIT
DLR;DIGITAL REALTY;155.00;195.00;4.80;3.10;T3;REIT
VTR;VENTAS INC;58.00;73.00;2.32;4.00;T3;REIT
SBAC;SBA COMMUNICATIONS;230.00;290.00;3.36;1.46;T3;REIT
INVH;INVITATION HOMES;38.00;48.00;0.96;2.53;T3;REIT
AVB;AVALONBAY COMM;210.00;265.00;6.00;2.86;T3;REIT
EQR;EQUITY RESIDENT;78.00;98.00;2.60;3.33;T3;REIT
ARE;ALEXANDRIA REAL;125.00;158.00;5.00;4.00;T3;REIT
EPD;ENTERPRISE PRODUCTS;28.00;35.00;2.04;7.29;T2;MLP
ET;ENERGY TRANSFER;16.00;20.00;1.18;7.38;T2;MLP
WES;WESTERN MIDSTREAM;32.00;40.00;2.52;7.88;T2;MLP
MAIN;MAIN STREET CAPITAL;52.00;65.00;3.36;6.46;M;BDC
ARCC;ARES CAPITAL CORP;20.00;25.00;1.76;8.80;M;BDC
BXSL;BLACKSTONE SEC LEND;32.00;40.00;2.56;8.00;M;BDC
OBDC;BLUE OWL CAPITAL;16.00;20.00;1.48;9.25;M;BDC
HTGC;HERCULES CAPITAL;18.00;23.00;1.28;7.11;M;BDC
CSWC;CAPITAL SOUTHWEST;24.00;30.00;1.64;6.83;M;BDC
NEE;NEXTERA ENERGY;85.00;105.00;3.28;3.86;T3;UTIL
SO;SOUTHERN CO;80.00;95.00;2.84;3.55;T3;UTIL
DUK;DUKE ENERGY;100.00;120.00;4.14;4.14;T3;UTIL
D;DOMINION ENERGY;55.00;65.00;2.65;4.82;T3;UTIL
AEP;AMERICAN ELEC PWR;95.00;115.00;3.48;3.66;T3;UTIL
EXC;EXELON CORP;42.00;52.00;1.40;3.33;T3;UTIL
SRE;SEMPRA ENERGY;78.00;98.00;2.32;2.97;T3;UTIL
XEL;XCEL ENERGY INC;62.00;78.00;2.00;3.23;T3;UTIL
ES;EVERSOURCE ENERGY;82.00;103.00;3.12;3.80;T3;UTIL
WEC;WEC ENERGY GROUP;90.00;113.00;3.08;3.42;T3;UTIL
DTE;DTE ENERGY CO;115.00;145.00;3.84;3.34;T3;UTIL
ED;CONSOLIDATED EDISON;95.00;118.00;3.16;3.33;T3;UTIL
PEG;PUBLIC SVC ENT;78.00;98.00;2.20;2.82;T3;UTIL
T;AT&T INC;21.00;26.00;1.11;5.29;T2;HIGHY
VZ;VERIZON COMM;41.00;50.00;2.66;6.49;T2;HIGHY
MO;ALTRIA GROUP;50.00;65.00;3.92;7.84;T2;HIGHY
PFE;PFIZER INC;28.00;35.00;1.68;6.00;T2;HIGHY
WBA;WALGREENS;15.00;22.00;1.00;6.67;T2;HIGHY
BMY;BRISTOL MYERS;52.00;65.00;2.32;4.46;T2;HIGHY
GILD;GILEAD SCIENCES;82.00;102.00;2.88;3.51;T2;HIGHY
KHC;KRAFT HEINZ CO;35.00;45.00;1.60;4.57;T2;HIGHY
FLO;FLOWERS FOODS;24.00;30.00;0.94;3.92;T3;HIGHY
"""

def expandir_meses_brasil(mes_ancora, frequencia):
    if not mes_ancora or mes_ancora not in MESES_ANO: return []
    idx = MESES_ANO.index(mes_ancora)
    if frequencia == "M": return MESES_ANO[:]
    elif frequencia == "B": return [MESES_ANO[(idx + i * 2) % 12] for i in range(6)]
    elif frequencia == "T": return [MESES_ANO[(idx + i * 3) % 12] for i in range(4)]
    elif frequencia == "S": return [MESES_ANO[(idx + i * 6) % 12] for i in range(2)]
    else: return [mes_ancora]

def _parse_base(raw_str, mercado):
    lista = []
    for linha in raw_str.strip().splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#"): continue
        campos = (linha.split(";") + [""] * 9)[:9]
        t, nome, p, teto, dpa, dy, campo7, campo8, categoria = campos
        if mercado == "BR":
            mes_ancora, frequencia = campo7, campo8 or "A"
            meses_pagamento = expandir_meses_brasil(mes_ancora, frequencia)
            divisor = FREQ_BR_DIVISOR.get(frequencia, 1)
            freq_label = {"M": "MENSAL", "B": "BIMESTRAL", "T": "TRIMESTRAL", "S": "SEMESTRAL", "A": "ANUAL"}.get(frequencia, "ANUAL")
        else:
            ciclo = campo7
            meses_pagamento = CICLOS_EUA.get(ciclo, [])
            divisor = FREQ_EUA_DIVISOR.get(ciclo, 4)
            freq_label = "MENSAL" if ciclo == "M" else ciclo
            frequencia = ciclo
        lista.append({"ticker": t, "empresa": nome, "mercado": mercado,
            "categoria": categoria or ("B3" if mercado == "BR" else "US"),
            "preco": float(p) if p else 0.0, "preco_teto": float(teto) if teto else 0.0,
            "dpa_projetivo": float(dpa) if dpa else 0.0, "dy_projetivo": float(dy) if dy else 0.0,
            "mdi": campo7, "frequencia": frequencia, "meses_pagamento": meses_pagamento,
            "divisor": divisor, "freq_label": freq_label})
    return lista

EMPRESAS_LISTA_TODAS = _parse_base(_BASE_RAW_BR, "BR") + _parse_base(_BASE_RAW_US, "US")
EMPRESAS_DICT = {e["ticker"]: e for e in EMPRESAS_LISTA_TODAS}

def calendario_mdi(mercado_filtro=None):
    cal = {m: [] for m in MESES_ANO}
    for e in EMPRESAS_LISTA_TODAS:
        if mercado_filtro and e["mercado"] != mercado_filtro: continue
        if e["preco"] <= 0 or e["dy_projetivo"] <= 0: continue
        for mes in e.get("meses_pagamento", []):
            if mes in cal:
                c = dict(e); c["mes_referencia"] = mes; cal[mes].append(c)
    for mes in cal: cal[mes].sort(key=lambda x: x["dy_projetivo"], reverse=True)
    return cal

def sigla_busca_yfinance(t, mercado="BR"):
    if t.endswith("=F") or "." in t: return t
    if mercado == "BR" and any(c.isdigit() for c in t): return t + ".SA"
    return t

def _fmt_payout(v):
    if v is None or (isinstance(v, float) and pd.isna(v)): return "N/D"
    flag = " 🚨" if v > 100 else (" ⚠️" if v > 90 else "")
    return f"{v:.1f}%{flag}"

def _finalizar_figura(fig, titulo, altura=460):
    fig.update_layout(title=dict(text=f"<b>{titulo}</b>", x=0.5, xanchor='center', font=dict(size=16)),
        height=altura, template='plotly_white', hovermode='x unified',
        legend=dict(orientation='h', yanchor='top', y=-0.15, x=0, font=dict(size=10)),
        margin=dict(l=60, r=30, t=50, b=90))
    return fig

def _folga_eixo_y(fig, vals):
    vmax = max(vals) * 1.25 if max(vals) > 0 else 1
    vmin = min(0, min(vals) * 1.25)
    fig.update_yaxes(range=[vmin, vmax])

def graf_preco_tetos(a):
    m, hist = a['moeda'], a['hist_1y']
    if hist.empty: return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'], mode='lines', name='Preço Fechamento', line=dict(color='royalblue', width=2)))
    if a['min_52w'] > 0: fig.add_hrect(y0=a['min_52w'], y1=a['preco'] * 0.95, fillcolor="red", opacity=0.05, line_width=0, annotation_text="Zona Bear (Suporte)", annotation_position="bottom right")
    if a['max_52w'] > 0: fig.add_hrect(y0=a['preco'] * 1.05, y1=a['max_52w'], fillcolor="green", opacity=0.05, line_width=0, annotation_text="Zona Bull (Alvo)", annotation_position="top right")
    for nome, val, cor, dash in [("Teto Bazin Médio", a['tetos']['medio_4y'], 'green', 'dash'), ("Teto Bazin Projetivo", a['tetos']['proj_liq'], 'mediumseagreen', 'dashdot'), ("Valor Graham", a['v_graham'], 'orange', 'dot')]:
        if val and val > 0:
            fig.add_trace(go.Scatter(x=[hist.index[0], hist.index[-1]], y=[val, val], mode='lines', name=f"{nome} ({m}{val:.2f})", line=dict(color=cor, width=2, dash=dash)))
    if 'niveis_compra' in a:
        for nome, val, cor in [("Nível 1 Agressivo", a['niveis_compra']['n1'], 'yellow'), ("Nível 2 Moderado", a['niveis_compra']['n2'], 'orange'), ("Nível 3 Conservador", a['niveis_compra']['n3'], 'red')]:
            if val > 0: fig.add_trace(go.Scatter(x=[hist.index[0], hist.index[-1]], y=[val, val], mode='lines', name=f"{nome} ({m}{val:.2f})", line=dict(color=cor, width=1.5, dash='dot')))
    fig.update_yaxes(title_text=f"Preço ({m})")
    return _finalizar_figura(fig, f"{a['ticker']} — Preço × Tetos × Zonas de Assimetria")

def graf_dpa_anual(a):
    m, divs_ano = a['moeda'], a['divs_por_ano']
    if divs_ano.empty: return None
    ano_atual = pd.Timestamp.now().year
    labels = [f"{d.year}*" if d.year == ano_atual else str(d.year) for d in divs_ano.index]
    vals = list(divs_ano.values)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=vals, name='DPA do ano', marker_color='teal', text=[f"{v:.4f}" for v in vals], textposition='outside'))
    fig.add_trace(go.Scatter(x=labels, y=[a['dpa_medio_4y']] * len(labels), mode='lines', name=f"DPA Médio 4a ({m}{a['dpa_medio_4y']:.4f})", line=dict(color='purple', width=2, dash='dash')))
    _folga_eixo_y(fig, vals)
    fig.update_yaxes(title_text=f"DPA ({m})")
    return _finalizar_figura(fig, f"{a['ticker']} — DPA por ano")

def graf_macro(a):
    m, hist = a['moeda'], a['hist_1y']
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'], mode='lines', name='Preço (1d)', line=dict(color='royalblue', width=2)))
    if a['sma200'] is not None:
        fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'].rolling(200).mean(), mode='lines', name=f"MM200 1d ({m}{a['sma200']:.2f})", line=dict(color='purple', width=2)))
    fig.update_yaxes(title_text=f"Preço ({m})")
    return _finalizar_figura(fig, f"{a['ticker']} — Tendência macro (diário × MM200)")

def graf_volatilidade(a):
    hist = a['hist_1y']
    if hist.empty: return None
    ret = hist['Close'].pct_change().dropna() * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ret.index, y=ret, mode='lines', name='Retorno Diário (%)', line=dict(color='royalblue', width=1)))
    fig.add_trace(go.Scatter(x=[ret.index[0], ret.index[-1]], y=[0, 0], mode='lines', name='Zero', line=dict(color='black', width=1, dash='dot')))
    std, mean = ret.std(), ret.mean()
    for i, cor in enumerate(['lightgreen', 'lightyellow', 'lightcoral'], 1):
        fig.add_hrect(y0=mean - i * std, y1=mean + i * std, fillcolor=cor, opacity=0.15, line_width=0, annotation_text=f"±{i}σ", annotation_position="top right")
    fig.update_yaxes(title_text="Retorno Diário (%)")
    return _finalizar_figura(fig, f"{a['ticker']} — Volatilidade Diária (bandas σ)")

def graf_qualidade(a):
    nomes = ['ROE', 'Payout', 'DY Médio', 'DY Projetivo']
    vals = [a['roe'], a['payout'], a['dys']['medio_4y'], a['dys']['proj_liq']]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=nomes, y=vals, marker_color='teal', text=[f"{v:.1f}%" for v in vals], textposition='outside'))
    fig.add_trace(go.Scatter(x=nomes, y=[ROE_MIN_SUSTENTAVEL] * len(nomes), mode='lines', name=f"ROE mín. ({ROE_MIN_SUSTENTAVEL:.0f}%)", line=dict(color='green', width=2, dash='dash')))
    _folga_eixo_y(fig, vals + [PAYOUT_MAX_BR])
    fig.update_yaxes(title_text="%")
    return _finalizar_figura(fig, f"{a['ticker']} — Qualidade & yield (%)")

def graf_fundamentos(a):
    m = a['moeda']
    nomes = ['Lucro/Ação', 'Patrim./Ação', 'DPA Médio', 'DPA Projetivo', 'FCF/Ação']
    vals = [a['eps'], a['bvps'], a['dpa_medio_4y'], a['dpa_proj_ttm_liq'], a['fcf_per_share']]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=nomes, y=vals, marker_color='steelblue', text=[f"{m}{v:.2f}" for v in vals], textposition='outside'))
    _folga_eixo_y(fig, vals)
    fig.update_yaxes(title_text=m)
    return _finalizar_figura(fig, f"{a['ticker']} — Fundamentos por ação ({m})")

def graf_simulacao(a, meta_mensal):
    if 'simulacao_renda' not in a or not a['simulacao_renda']: return None
    m = a['moeda']; sim = a['simulacao_renda']
    anos = [k for k in sim.keys() if k != 'inicial']
    if not anos: return None
    renda = [sim[x]['renda_anual'] for x in anos]
    nacoes = [sim[x]['acoes'] for x in anos]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=anos, y=renda, name=f'Renda Anual ({m})', marker_color='teal', text=[f"{m}{v:.0f}" for v in renda], textposition='outside'))
    fig.add_trace(go.Scatter(x=anos, y=nacoes, name='Nº Ações', mode='lines+markers', line=dict(color='orange', width=2), yaxis='y2'))
    fig.update_layout(yaxis=dict(title_text=f"Renda Anual ({m})"), yaxis2=dict(title_text='Nº Ações', overlaying='y', side='right', title_font=dict(color='orange')))
    return _finalizar_figura(fig, f"{a['ticker']} — Projeção de Renda (meta: {m}{meta_mensal:.0f}/mês)")

def graf_daytrade(a):
    m, h1 = a['moeda'], a['hist_1h_dt']
    if h1 is None or h1.empty: return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h1.index, y=h1['Close'], mode='lines', name='Preço (1h)', line=dict(color='royalblue', width=1.5)))
    if a['sma200_1h'] is not None:
        fig.add_trace(go.Scatter(x=h1.index, y=h1['Close'].rolling(200).mean(), mode='lines', name=f"MM200 1h ({m}{a['sma200_1h']:.2f})", line=dict(color='red', width=1.5, dash='dashdot')))
    for nome, val, cor in [("Entrada (suporte)", a['p_sup'], 'blue'), ("Stop Loss", a['p_stop'], 'red'), ("Take Profit", a['p_alvo'], 'green')]:
        fig.add_trace(go.Scatter(x=[h1.index[0], h1.index[-1]], y=[val, val], mode='lines', name=f"{nome} ({m}{val:.2f})", line=dict(color=cor, width=1.5, dash='dot')))
    fig.update_yaxes(title_text=f"Preço ({m})")
    return _finalizar_figura(fig, f"{a['ticker']} — Day Trade (1h)")

def calcular_rsi(prices, period=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    return (100 - (100 / (1 + rs))).fillna(50)

def calcular_atr_intra(high, low, close, period=14):
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()

def calcular_vwap_intra(high, low, close, volume):
    tp = (high + low + close) / 3
    return (tp * volume).cumsum() / volume.cumsum()

def render_aba_daytrade(ticker, capital, risco_pct):
    moeda = "R$" if ticker.endswith(".SA") else "$"
    try:
        h1 = buscar_dados_inteligente(ticker, periodo="3mo", intervalo="1h")
    except Exception as e:
        st.error(f"Erro ao buscar dados: {e}"); return
    if h1 is None or h1.empty or len(h1) < 50:
        st.warning("⚠️ Dados intraday insuficientes (Yahoo limita histórico 1h a ~3 meses)."); return
    h1 = h1.tail(220)
    rsi = calcular_rsi(h1["Close"]); atr = calcular_atr_intra(h1["High"], h1["Low"], h1["Close"])
    vwap = calcular_vwap_intra(h1["High"], h1["Low"], h1["Close"], h1["Volume"])
    sma200 = h1["Close"].rolling(200).mean() if len(h1) >= 200 else None
    preco_atual = float(h1["Close"].iloc[-1]); rsi_atual = float(rsi.iloc[-1])
    atr_atual = float(atr.iloc[-1]); vwap_atual = float(vwap.iloc[-1])
    fig1 = go.Figure()
    fig1.add_trace(go.Candlestick(x=h1.index, open=h1["Open"], high=h1["High"],
        low=h1["Low"], close=h1["Close"], name="Preço (1h)",
        increasing_line_color="green", decreasing_line_color="red"))
    fig1.add_trace(go.Scatter(x=h1.index, y=vwap, name=f"VWAP ({moeda}{vwap_atual:.2f})", line=dict(color="orange", width=2)))
    if sma200 is not None:
        fig1.add_trace(go.Scatter(x=h1.index, y=sma200, name="MM200 1h", line=dict(color="purple", width=1.5, dash="dash")))
    fig1.update_layout(xaxis_rangeslider_visible=False)
    st.plotly_chart(_finalizar_figura(fig1, f"{ticker} — Day Trade (1h)", 500), use_container_width=True)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=h1.index, y=rsi, name="RSI (14)", line=dict(color="royalblue", width=2)))
    fig2.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Sobrecompra (70)")
    fig2.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Sobrevenda (30)")
    fig2.add_hline(y=50, line_dash="dot", line_color="gray")
    fig2.update_yaxes(range=[0, 100])
    st.plotly_chart(_finalizar_figura(fig2, f"RSI — {rsi_atual:.1f}", 300), use_container_width=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RSI (14)", f"{rsi_atual:.1f}",
              "🔴 SOBRECOMPRA" if rsi_atual > 70 else ("🟢 SOBREVENDA" if rsi_atual < 30 else "⚪ NEUTRO"))
    c2.metric("ATR (14)", f"{moeda}{atr_atual:.2f}", "Volatilidade")
    c3.metric("Preço vs VWAP", f"{((preco_atual / vwap_atual) - 1) * 100:+.2f}%",
              "Acima" if preco_atual > vwap_atual else "Abaixo")
    if sma200 is not None:
        sma_val = float(sma200.iloc[-1])
        c4.metric("Preço vs MM200", f"{((preco_atual / sma_val) - 1) * 100:+.2f}%",
                  "Bullish" if preco_atual > sma_val else "Bearish")
    else:
        c4.metric("MM200", "N/D", "dados insuf.")
    st.subheader("📊 Gestão de Risco")
    risco_valor = capital * (risco_pct / 100)
    stop_dist = 2 * atr_atual
    qtd_risco = int(risco_valor // stop_dist) if stop_dist > 0 else 0
    g1, g2, g3 = st.columns(3)
    g1.metric("Risco por Trade", f"{moeda}{risco_valor:,.2f}", f"{risco_pct}% do capital")
    g2.metric("Stop Loss (2×ATR)", f"{moeda}{stop_dist:.2f}/ação", f"Stop em {moeda}{preco_atual - stop_dist:.2f}")
    g3.metric("Posição Máxima", f"{qtd_risco} ações", f"{moeda}{qtd_risco * preco_atual:,.2f}")
    st.subheader("🎯 Sinais de Entrada")
    sinais = []
    if rsi_atual < 30 and preco_atual > vwap_atual:
        sinais.append("🟢 **COMPRA FORTE**: RSI sobrevendido + preço acima da VWAP")
    elif rsi_atual > 70 and preco_atual < vwap_atual:
        sinais.append("🔴 **VENDA FORTE**: RSI sobrecomprado + preço abaixo da VWAP")
    elif rsi_atual < 40 and preco_atual > vwap_atual:
        sinais.append("🟡 **COMPRA FRACA**: RSI baixo + preço acima da VWAP")
    elif rsi_atual > 60 and preco_atual < vwap_atual:
        sinais.append("🟡 **VENDA FRACA**: RSI alto + preço abaixo da VWAP")
    if sma200 is not None:
        if preco_atual > float(sma200.iloc[-1]) * 1.02:
            sinais.append("📈 **TENDÊNCIA DE ALTA**: Preço 2%+ acima da MM200")
        elif preco_atual < float(sma200.iloc[-1]) * 0.98:
            sinais.append("📉 **TENDÊNCIA DE BAIXA**: Preço 2%+ abaixo da MM200")
    if not sinais:
        sinais.append("⚪ **SEM SINAL CLARO**: Aguardar confirmação de tendência")
    for s in sinais: st.markdown(s)
    st.subheader("📍 Suporte e Resistência (1×ATR)")
    s1, s2 = st.columns(2)
    s1.metric("Suporte", f"{moeda}{preco_atual - atr_atual:.2f}", f"-{atr_atual:.2f}")
    s2.metric("Resistência", f"{moeda}{preco_atual + atr_atual:.2f}", f"+{atr_atual:.2f}")

def _norm_cdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def black_scholes(S, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0: return max(S - K, 0.0) if tipo == "call" else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T)); d2 = d1 - sigma * math.sqrt(T)
    if tipo == "call": return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)

def gregas_opcao(S, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0: return {"delta": (1.0 if tipo == "call" and S > K else 0.0), "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
    d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T)); d2 = d1 - sigma * math.sqrt(T)
    pdf = math.exp(-d1 ** 2 / 2) / math.sqrt(2 * math.pi)
    delta = _norm_cdf(d1) if tipo == "call" else _norm_cdf(d1) - 1
    gamma = pdf / (S * sigma * math.sqrt(T)); vega = S * pdf * math.sqrt(T) / 100
    theta_anual = -S * pdf * sigma / (2 * math.sqrt(T))
    if tipo == "call":
        theta_anual -= r * K * math.exp(-r * T) * _norm_cdf(d2); rho = K * T * math.exp(-r * T) * _norm_cdf(d2) / 100
    else:
        theta_anual += r * K * math.exp(-r * T) * _norm_cdf(-d2); rho = -K * T * math.exp(-r * T) * _norm_cdf(-d2) / 100
    return {"delta": delta, "gamma": gamma, "theta": theta_anual / 365, "vega": vega, "rho": rho}

@st.cache_data(ttl=600, show_spinner=False)
def buscar_cadeia_opcoes(ticker):
    try:
        vencs = yf.Ticker(ticker).options
        return list(vencs) if vencs else None
    except Exception: return None

@st.cache_data(ttl=600, show_spinner=False)
def buscar_chain_data(ticker, venc):
    try:
        oc = yf.Ticker(ticker).option_chain(venc)
        return oc.calls.copy(), oc.puts.copy()
    except Exception: return None, None

@st.cache_data(ttl=600, show_spinner=False)
def spot_atual(ticker):
    try:
        h = yf.Ticker(ticker).history(period="5d", interval="1d")
        return float(h["Close"].iloc[-1]) if not h.empty else None
    except Exception: return None

@st.cache_data(ttl=3600, show_spinner=False)
def metricas_iv(ticker):
    try:
        asset = yf.Ticker(ticker)
        hist = asset.history(period="1y", interval="1d")
        if hist.empty or len(hist) < 60: return None
        ret = hist["Close"].pct_change().dropna()
        hv = ret.rolling(30).std().dropna() * np.sqrt(252) * 100
        if hv.empty: return None
        hv30 = float(ret.tail(30).std() * np.sqrt(252) * 100)
        spot = float(hist["Close"].iloc[-1])
        iv_atm = None; vencs = asset.options
        if vencs:
            oc = asset.option_chain(vencs[0])
            if not oc.calls.empty:
                i = (oc.calls["strike"] - spot).abs().idxmin(); iv_atm = float(oc.calls.loc[i, "impliedVolatility"]) * 100
            if not oc.puts.empty:
                j = (oc.puts["strike"] - spot).abs().idxmin(); ivp = float(oc.puts.loc[j, "impliedVolatility"]) * 100
                iv_atm = (iv_atm + ivp) / 2 if iv_atm else ivp
        hv_min = float(hv.min()); hv_max = float(hv.max())
        iv_rank = max(0.0, min(100.0, (iv_atm - hv_min) / (hv_max - hv_min) * 100)) if (iv_atm and hv_max > hv_min) else None
        iv_pct = float((hv < iv_atm).mean() * 100) if iv_atm else None
        return {"spot": spot, "hv30": hv30, "iv_atm": iv_atm, "iv_rank": iv_rank, "iv_pct": iv_pct, "hv_min": hv_min, "hv_max": hv_max}
    except Exception: return None

def _prem(df, K):
    row = df[df["strike"] == K]
    if row.empty: return 0.0
    r0 = row.iloc[0]
    bp = float(r0.get("bid", 0) or 0); ap = float(r0.get("ask", 0) or 0)
    if bp > 0 and ap > 0: return (bp + ap) / 2
    return float(r0.get("lastPrice", 0) or 0)

def chain_sintetica(spot, vol_pct, r):
    sigma = vol_pct / 100 if vol_pct > 0 else 0.25
    T = 30 / 365
    ks = [round(spot * (1 + k * 0.025), 2) for k in range(-8, 9)]
    calls = []; puts = []
    for K in ks:
        m = math.log(K / spot); iv_s = sigma * (1 + 2.0 * m * m + 0.3 * max(-m, 0))
        c = black_scholes(spot, K, T, r, iv_s, "call"); p = black_scholes(spot, K, T, r, iv_s, "put")
        calls.append({"strike": float(K), "bid": c * 0.97, "ask": c * 1.03, "lastPrice": c, "volume": 0, "openInterest": 0, "impliedVolatility": iv_s, "inTheMoney": K < spot})
        puts.append({"strike": float(K), "bid": p * 0.97, "ask": p * 1.03, "lastPrice": p, "volume": 0, "openInterest": 0, "impliedVolatility": iv_s, "inTheMoney": K > spot})
    return pd.DataFrame(calls), pd.DataFrame(puts)

def montar_estrategia(nome, calls, puts, S0):
    ks = sorted([float(k) for k in calls["strike"].unique()])
    if not ks: return None, None
    katm = min(ks, key=lambda k: abs(k - S0)); idx = ks.index(katm)
    k_up = ks[min(idx + 2, len(ks) - 1)]; k_dn = ks[max(idx - 2, 0)]
    k_up2 = ks[min(idx + 4, len(ks) - 1)]; k_dn2 = ks[max(idx - 4, 0)]
    pc_atm = _prem(calls, katm); pp_atm = _prem(puts, katm)
    pc_up = _prem(calls, k_up); pp_dn = _prem(puts, k_dn)
    pc_up2 = _prem(calls, k_up2); pp_dn2 = _prem(puts, k_dn2)
    if nome == "Covered Call": legs = [("stock", 1, 0.0, 0.0), ("call", -1, katm, pc_atm)]; desc = "Ação comprada + Call vendida ATM — renda de prêmio, limita alta no strike."
    elif nome == "Cash-Secured Put": legs = [("put", -1, katm, pp_atm)]; desc = "Put vendida ATM com caixa reservado — coleta prêmio; risco de comprar a ação no strike."
    elif nome == "Trava de Alta (Bull Call Spread)": legs = [("call", 1, katm, pc_atm), ("call", -1, k_up, pc_up)]; desc = "Call comprada ATM + Call vendida OTM — aposta de alta com custo limitado."
    elif nome == "Trava de Baixa (Bear Put Spread)": legs = [("put", 1, katm, pp_atm), ("put", -1, k_dn, pp_dn)]; desc = "Put comprada ATM + Put vendida OTM — aposta de baixa com custo limitado."
    elif nome == "Straddle Comprado": legs = [("call", 1, katm, pc_atm), ("put", 1, katm, pp_atm)]; desc = "Call + Put compradas no mesmo strike — lucro com grande movimento em qualquer direção."
    else: legs = [("put", -1, k_dn, pp_dn), ("put", 1, k_dn2, pp_dn2), ("call", -1, k_up, pc_up), ("call", 1, k_up2, pc_up2)]; desc = "Iron Condor: puts e calls vendidas com alas compradas — lucro com mercado lateral."
    return legs, desc

def calcular_payoff(legs, S0):
    st_range = np.linspace(S0 * 0.5, S0 * 1.5, 201); vals = []
    for stt in st_range:
        pl = 0.0
        for tipo, lado, K, prem in legs:
            if tipo == "stock": pl += lado * (stt - S0)
            elif tipo == "call": pl += lado * max(stt - K, 0.0) - lado * prem
            else: pl += lado * max(K - stt, 0.0) - lado * prem
        vals.append(pl)
    return st_range, np.array(vals)

def graf_payoff(legs, S0, nome):
    st_range, vals = calcular_payoff(legs, S0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=st_range, y=vals, mode="lines", name="Payoff no vencimento", line=dict(color="royalblue", width=2)))
    fig.add_hline(y=0, line_dash="dot", line_color="black")
    fig.add_vline(x=S0, line_dash="dot", line_color="gray", annotation_text="Preço atual")
    fig.update_layout(title=dict(text=f"<b>{nome} — Payoff no Vencimento</b>", x=0.5), height=420, template="plotly_white", margin=dict(l=60, r=30, t=50, b=60))
    return fig, st_range, vals

def _breakevens(st_range, vals):
    bes = []
    for i in range(1, len(vals)):
        if (vals[i - 1] < 0 < vals[i]) or (vals[i - 1] > 0 > vals[i]):
            d = abs(vals[i - 1]) + abs(vals[i]); f = abs(vals[i - 1]) / d if d > 0 else 0.5
            bes.append(float(st_range[i - 1] + f * (st_range[i] - st_range[i - 1])))
    return bes

def graf_mapa_estrategia(legs, S0, nome):
    st_range, vals = calcular_payoff(legs, S0); bes = _breakevens(st_range, vals)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=st_range, y=vals, mode="lines", name=f"Payoff {nome}", line=dict(color="royalblue", width=3)))
    fig.add_hline(y=0, line_color="black", line_width=1)
    lo, hi = float(st_range[0]), float(st_range[-1])
    if len(bes) >= 2:
        b1, b2 = bes[0], bes[-1]
        fig.add_vrect(x0=lo, x1=b1, fillcolor="red", opacity=0.12, line_width=0, annotation_text="prejuízo", annotation_position="top left")
        fig.add_vrect(x0=b1, x1=b2, fillcolor="green", opacity=0.10, line_width=0, annotation_text="CENÁRIO BOM (lucro)", annotation_position="top")
        fig.add_vrect(x0=b2, x1=hi, fillcolor="red", opacity=0.12, line_width=0, annotation_text="prejuízo", annotation_position="top right")
        fig.add_vline(x=b1, line_dash="dash", line_color="orange", annotation_text=f"BE {b1:.2f}")
        fig.add_vline(x=b2, line_dash="dash", line_color="orange", annotation_text=f"BE {b2:.2f}")
    elif bes:
        be = bes[0]
        fig.add_vrect(x0=lo, x1=be, fillcolor="red", opacity=0.12, line_width=0, annotation_text="CENÁRIO RUIM (prejuízo)", annotation_position="top left")
        fig.add_vrect(x0=be, x1=hi, fillcolor="green", opacity=0.10, line_width=0, annotation_text="CENÁRIO BOM (lucro)", annotation_position="top right")
        fig.add_vline(x=be, line_dash="dash", line_color="orange", annotation_text=f"Breakeven {be:.2f}")
    fig.add_vline(x=S0, line_dash="dot", line_color="gray", annotation_text=f"Preço atual {S0:.2f}")
    vmax = float(vals.max()); vmin = float(vals.min())
    if vmax > 0: fig.add_hline(y=vmax, line_dash="dot", line_color="green", annotation_text=f"Lucro máx {vmax:.2f}")
    if vmin < 0: fig.add_hline(y=vmin, line_dash="dot", line_color="red", annotation_text=f"Prejuízo máx {vmin:.2f}")
    fig.update_layout(title=dict(text=f"<b>{nome} — Mapa de Entrada/Saída e Cenários</b>", x=0.5), height=460, template="plotly_white",
        xaxis_title="Preço do ativo no vencimento", yaxis_title="Lucro/Prejuízo por ação", margin=dict(l=60, r=30, t=50, b=60),
        legend=dict(orientation="h", yanchor="top", y=-0.15, x=0))
    return fig

@st.cache_data(ttl=600, show_spinner=False)
def covered_call_sugerida(ticker, spot):
    try:
        asset = yf.Ticker(ticker); vencs = asset.options
        if not vencs: return None
        hoje = pd.Timestamp.now(); alvo = hoje + pd.Timedelta(days=30)
        venc = min(vencs, key=lambda v: abs((pd.Timestamp(v) - alvo).days))
        oc = asset.option_chain(venc); calls = oc.calls
        otms = calls[calls["strike"] > spot]
        if otms.empty: return None
        row = otms.sort_values("strike").iloc[0]; K = float(row["strike"])
        bp = float(row.get("bid", 0) or 0); ap = float(row.get("ask", 0) or 0)
        prem = (bp + ap) / 2 if bp > 0 and ap > 0 else float(row.get("lastPrice", 0) or 0)
        if prem <= 0: return None
        dte = max((pd.Timestamp(venc) - hoje).days, 1); rend = prem / spot * 100
        return {"venc": venc, "strike": K, "premio": prem, "dte": dte, "rend_pct": rend, "rend_ano": rend * 365 / dte, "sim": False}
    except Exception: return None

def covered_call_simulada(ticker, spot, vol_pct):
    try:
        sigma = vol_pct / 100 if vol_pct > 0 else 0.25
        r = 0.105 if ticker.endswith(".SA") else 0.045
        K = round(spot * 1.05, 2)
        prem = black_scholes(spot, K, 30 / 365, r, sigma, "call")
        if prem <= 0: return None
        rend = prem / spot * 100
        return {"venc": "simulado (30d)", "strike": K, "premio": prem, "dte": 30, "rend_pct": rend, "rend_ano": rend * 365 / 30, "sim": True}
    except Exception: return None

@st.cache_data(ttl=3600, show_spinner=False)
def buscar_dados_ticker(ticker, capital_conta, qtd_desejada, risco_max_desejado, meta_renda_mensal=500):
    try:
        is_future = ticker.endswith("=F") or ticker in ESPECIFICACOES_FUTUROS
        moeda = "R$" if ticker.endswith(".SA") else "$"
        mercado = "BR" if ticker.endswith(".SA") else "US"
        
        hist_1y = buscar_dados_inteligente(ticker, periodo="6y", intervalo="1d")
        hist_1d = buscar_dados_inteligente(ticker, periodo="1mo", intervalo="1d")
        hist_1h_dt = buscar_dados_inteligente(ticker, periodo="3mo", intervalo="1h")
        info = buscar_info_ativo(ticker) or {}
        
        if hist_1y is None or hist_1y.empty or hist_1d is None or hist_1d.empty: 
            return None, None
            
        preco = float(hist_1y['Close'].iloc[-1])
        hv = hist_1y.dropna(subset=['Low', 'High', 'Close'])
        
        min_52w = float(hv['Low'].tail(252).min()) if len(hv) >= 252 else float(hv['Low'].min())
        min_4y = float(hv['Low'].tail(252 * 4).min()) if len(hv) >= 252 * 4 else min_52w
        min_6y = float(hv['Low'].min())
        max_52w = float(hv['High'].tail(252).max()) if len(hv) >= 252 else float(hv['High'].max())
        
        dist_minima_pct = ((preco - min_52w) / min_52w) * 100 if min_52w > 0 else 0.0
        rd = hist_1y['Close'].pct_change().dropna()
        
        vol_30d = float(rd.tail(30).std() * np.sqrt(252) * 100) if len(rd) >= 30 else 0.0
        vol_90d = float(rd.tail(90).std() * np.sqrt(252) * 100) if len(rd) >= 90 else 0.0
        vol_1y = float(rd.std() * np.sqrt(252) * 100) if len(rd) >= 20 else 0.0
        
        beta = float(info.get("beta", 0) or 0)
        class_vol = "BAIXA" if vol_1y < 15 else "MÉDIA" if vol_1y < 30 else "ALTA"
        
        def calcular_atr(df):
            if df.empty or len(df) < 2: return 0.0
            df = df.copy()
            df['TR'] = df.apply(lambda r: max(r['High'] - r['Low'], abs(r['High'] - r['Close']), abs(r['Low'] - r['Close'])), axis=1)
            return float(df['TR'].tail(14).mean())
        
        atr_1d = calcular_atr(hist_1d)
        if atr_1d <= 0: atr_1d = preco * 0.02
        
        if len(hist_1y) >= 200:
            sma200 = float(hist_1y['Close'].rolling(200).mean().iloc[-1])
            d = ((preco - sma200) / sma200) * 100
            status_sma200 = (f"ALTA MACRO (+{d:.1f}%)" if preco >= sma200 else f"BAIXA MACRO ({d:.1f}%)")
        else:
            sma200, status_sma200 = None, "DADOS INSUFICIENTES"
        
        sma200_1h = float(hist_1h_dt['Close'].rolling(200).mean().iloc[-1]) if len(hist_1h_dt) >= 200 else None
        
        multiplier = ESPECIFICACOES_FUTUROS.get(ticker, {}).get("multiplier", 1) if is_future else 1
        margin_req = ESPECIFICACOES_FUTUROS.get(ticker, {}).get("margin", 0) if is_future else 0
        dist_stop = max(atr_1d * 0.5, preco * 0.005) if not is_future else atr_1d * 0.5
        p_sup, p_stop, p_alvo = preco - dist_stop, preco - 2 * dist_stop, preco + dist_stop
        risco_fin = dist_stop * multiplier * qtd_desejada
        
        if is_future and (margin_req * qtd_desejada) > capital_conta:
            ver_dt = "MARGEM INSUFICIENTE"
        elif risco_fin > risco_max_desejado:
            ver_dt = "RISCO ACIMA DO LIMITE"
        else:
            ver_dt = "DENTRO DO GERENCIAMENTO"
        
        eps = float(info.get("trailingEps", 0) or 0)
        bvps = float(info.get("bookValue", 0) or 0)
        peg = float(info.get("pegRatio", 0) or 0)
        ev_ebitda = float(info.get("enterpriseToEbitda", 0) or 0)
        fcf = float(info.get("freeCashflow", 0) or 0)
        shares = float(info.get("sharesOutstanding", 0) or 1)
        roe = float(info.get("returnOnEquity", 0) or 0) * 100
        payout = float(info.get("payoutRatio", 0) or 0) * 100
        divida_ebitda = float(info.get("netDebtToEbitda", 0) or 0)
        fcf_per_share = fcf / shares if shares > 0 else 0
        
        roe_4y = roe
        roe_6y = roe
        
        try: 
            asset_temp = yf.Ticker(ticker)
            divs = asset_temp.dividends
        except Exception: 
            divs = pd.Series(dtype=float)
            
        if divs is None: divs = pd.Series(dtype=float)
        if not divs.empty and getattr(divs.index, "tz", None) is not None:
            divs = divs.copy()
            divs.index = divs.index.tz_convert("UTC").tz_localize(None)
        
        meses_mdi = "N/A"
        divs_por_ano = pd.Series(dtype=float)
        cagr_5y = 0.0
        dpa_medio_3y = dpa_medio_4y = dpa_medio_6y = dpa_proj_ttm = 0.0
        
        if not divs.empty:
            divs_por_ano = divs.resample('YE').sum()
            if len(divs_por_ano) > 0:
                ano_atual = pd.Timestamp.now().year
                if len(divs_por_ano) == 1 and divs_por_ano.index[-1].year == ano_atual:
                    cheios = pd.Series(dtype=float)
                else:
                    cheios = divs_por_ano.iloc[:-1] if divs_por_ano.index[-1].year == ano_atual else divs_por_ano
                
                def media_n(n):
                    if len(cheios) == 0: return 0.0
                    val = cheios.tail(n).mean() if len(cheios) >= n else cheios.mean()
                    return float(val) if pd.notna(val) else 0.0
                
                dpa_medio_3y = media_n(3)
                dpa_medio_4y = media_n(4)
                dpa_medio_6y = media_n(6)
                dpa_proj_ttm = float(divs[divs.index >= pd.Timestamp.now() - pd.DateOffset(years=1)].sum())
                
                janela_cagr = cheios.tail(5)
                if len(janela_cagr) >= 5 and janela_cagr.iloc[0] > 0:
                    cagr_5y = min(max(((janela_cagr.iloc[-1] / janela_cagr.iloc[0]) ** (1/5) - 1) * 100, -20), CAGR_MAXIMO)
                else:
                    cagr_5y = 5.0
                
                try:
                    mn = {1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun", 
                          7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez"}
                    top = divs.index.month.value_counts().head(4).index.tolist()
                    meses_mdi = ", ".join(mn[m] for m in top)
                except Exception:
                    pass
        
        dpa_proj_fwd = float(info.get("dividendRate", 0) or 0.0)
        dy_bazin_local = DY_BAZIN_BR if mercado == "BR" else DY_BAZIN_US
        
        if mercado == "BR":
            dpa_proj_ttm_liq = dpa_proj_ttm * (1 - IR_JCP_BR * PCT_JCP_ESTIMADO) if APLICAR_IR_JCP else dpa_proj_ttm
            if dpa_proj_ttm <= 0:
                dpa_proj_ttm = dpa_proj_ttm_liq = dpa_proj_fwd or dpa_medio_4y
        else:
            dpa_proj_ttm_liq = dpa_proj_ttm * (1 - IR_RETIDO_EUA)
            if dpa_proj_ttm <= 0:
                dpa_proj_ttm = dpa_proj_ttm_liq = (dpa_proj_fwd or dpa_medio_4y) * (1 - IR_RETIDO_EUA)
        
        if dpa_proj_fwd <= 0:
            dpa_proj_fwd = dpa_proj_ttm
        
        dys = {
            "atual": (dpa_proj_fwd / preco * 100) if preco > 0 else 0.0,
            "medio_3y": (dpa_medio_3y / preco * 100) if preco > 0 else 0.0,
            "medio_4y": (dpa_medio_4y / preco * 100) if preco > 0 else 0.0,
            "medio_6y": (dpa_medio_6y / preco * 100) if preco > 0 else 0.0,
            "proj_ttm": (dpa_proj_ttm / preco * 100) if preco > 0 else 0.0,
            "proj_liq": (dpa_proj_ttm_liq / preco * 100) if preco > 0 else 0.0,
            "proj_fwd": (dpa_proj_fwd / preco * 100) if preco > 0 else 0.0
        }
        
        tetos = {
            "medio_3y": (dpa_medio_3y / dy_bazin_local if dpa_medio_3y > 0 else 0.0),
            "medio_4y": (dpa_medio_4y / dy_bazin_local if dpa_medio_4y > 0 else 0.0),
            "medio_6y": (dpa_medio_6y / dy_bazin_local if dpa_medio_6y > 0 else 0.0),
            "proj_ttm": (dpa_proj_ttm / dy_bazin_local if dpa_proj_ttm > 0 else 0.0),
            "proj_liq": (dpa_proj_ttm_liq / dy_bazin_local if dpa_proj_ttm_liq > 0 else 0.0),
            "proj_fwd": (dpa_proj_fwd / dy_bazin_local if dpa_proj_fwd > 0 else 0.0)
        }
        
        v_graham = math.sqrt(GRAHAM_FACTOR * eps * bvps) if eps > 0 and bvps > 0 else 0.0
        m_seg_graham = ((v_graham - preco) / v_graham) * 100 if v_graham > 0 else 0.0
        chowder = dys['proj_liq'] + cagr_5y if mercado == "US" else 0.0
        growth = min(max(cagr_5y / 100, 0), 0.08)
        fair_gordon = dpa_proj_fwd / (0.10 - growth) if mercado == "US" and dpa_proj_fwd > 0 and 0.10 > growth else 0.0
        
        niveis = {
            'n1': preco * 0.97 if preco > 0 else 0,
            'n2': min_52w * 1.05 if min_52w > 0 else (sma200 * 0.95 if sma200 else 0),
            'n3': min(tetos['medio_4y'], v_graham) if tetos['medio_4y'] > 0 and v_graham > 0 else (tetos['medio_4y'] or v_graham or tetos['proj_liq'])
        }
        aloc = {'n1_pct': 30, 'n2_pct': 40, 'n3_pct': 30}
        
        simulacao = {}
        if dpa_proj_ttm_liq > 0 and preco > 0:
            meta_anual = meta_renda_mensal * 12
            acoes_nec = meta_anual / dpa_proj_ttm_liq
            inv_inicial = acoes_nec * preco
            for ano in [1, 3, 5, 10]:
                if REINVESTIMENTO_DRIP and cagr_5y > 0:
                    g = 1 + cagr_5y / 100
                    af = acoes_nec * (g ** ano)
                    rf = af * (dpa_proj_ttm_liq * (g ** ano))
                else:
                    af = acoes_nec
                    rf = meta_anual
                simulacao[ano] = {'acoes': af, 'renda_anual': rf, 'renda_mensal': rf / 12}
            simulacao['inicial'] = {'acoes': acoes_nec, 'investimento': inv_inicial, 'renda_mensal': meta_renda_mensal}
        
        fcf_yield = (fcf_per_share / preco) * 100 if preco > 0 else 0
        pts = 0
        
        if not is_future:
            if tetos["proj_liq"] > 0 and preco <= tetos["proj_liq"]: pts += 1
            if v_graham > 0 and preco <= v_graham: pts += 1
            if 0 < peg < 1.0: pts += 1
            if 0 < ev_ebitda < 12: pts += 1
            if fcf_yield >= 5.0: pts += 1
            if roe >= ROE_MIN_SUSTENTAVEL: pts += 1
            
            if mercado == "BR":
                ver_fund = "MUITO ATRATIVO" if pts >= 4 and payout <= PAYOUT_MAX_BR else "MODERADO" if pts >= 2 else "ESTICADO"
            else:
                pl = 90 if ticker in ["O"] else PAYOUT_MAX_US
                ver_fund = "MUITO ATRATIVO" if pts >= 4 and payout <= pl and chowder >= CHOWDER_DEFENSIVE else "MODERADO" if pts >= 2 or chowder >= 10 else "ESTICADO"
        else:
            ver_fund = "N/A"
        
        payout_4y = payout
        payout_6y = payout
        
        tabela = {
            "Ticker": ticker,
            "Mercado": "🇧🇷" if mercado == "BR" else "🇺🇸",
            "Preço": f"{moeda}{preco:.2f}",
            "Mín 52w": f"{moeda}{min_52w:.2f}",
            "Mín 4y": f"{moeda}{min_4y:.2f}",
            "Mín 6y": f"{moeda}{min_6y:.2f}",
            "Dist. Mín": f"{dist_minima_pct:.1f}%",
            "Stop": f"{moeda}{p_stop:.2f}",
            "Alvo": f"{moeda}{p_alvo:.2f}",
            "DPA Atual": f"{moeda}{dpa_proj_ttm_liq:.4f}",
            "DPA 4y": f"{moeda}{dpa_medio_4y:.4f}",
            "DPA 6y": f"{moeda}{dpa_medio_6y:.4f}",
            "DY Atual": f"{dys['atual']:.2f}%",
            "DY 4y": f"{dys['medio_4y']:.2f}%",
            "DY 6y": f"{dys['medio_6y']:.2f}%",
            "Teto 4y": f"{moeda}{tetos['medio_4y']:.2f}",
            "Teto 6y": f"{moeda}{tetos['medio_6y']:.2f}",
            "Graham": f"{moeda}{v_graham:.2f}" if v_graham > 0 else "N/A",
            "ROE": f"{roe:.1f}%",
            "ROE 4y": f"{roe_4y:.1f}%",
            "ROE 6y": f"{roe_6y:.1f}%",
            "Payout": f"{payout:.1f}%",
            "Payout 4y": f"{payout_4y:.1f}%",
            "Payout 6y": f"{payout_6y:.1f}%",
            "MDI": meses_mdi,
            "Veredito": ver_fund,
            "Vol 1y": f"{vol_1y:.1f}%",
            "Beta": f"{beta:.2f}" if beta else "N/A"
        }
        
        if mercado == "US":
            tabela["Chowder"] = f"{chowder:.1f}"
            tabela["Fair Value"] = f"${fair_gordon:.2f}" if fair_gordon > 0 else "N/A"
        
        analise = {
            "ticker": ticker,
            "is_future": is_future,
            "moeda": moeda,
            "mercado": mercado,
            "preco": preco,
            "min_52w": min_52w,
            "min_4y": min_4y,
            "min_6y": min_6y,
            "max_52w": max_52w,
            "dist_minima_pct": dist_minima_pct,
            "p_sup": p_sup,
            "p_stop": p_stop,
            "p_alvo": p_alvo,
            "ver_dt": ver_dt,
            "sma200": sma200,
            "status_sma200": status_sma200,
            "sma200_1h": sma200_1h,
            "roe": roe,
            "roe_4y": roe_4y,
            "roe_6y": roe_6y,
            "payout": payout,
            "payout_4y": payout_4y,
            "payout_6y": payout_6y,
            "divida_ebitda": divida_ebitda,
            "eps": eps,
            "bvps": bvps,
            "fcf_per_share": fcf_per_share,
            "meses_mdi": meses_mdi,
            "dpa_medio_3y": dpa_medio_3y,
            "dpa_medio_4y": dpa_medio_4y,
            "dpa_medio_6y": dpa_medio_6y,
            "dpa_proj_ttm_liq": dpa_proj_ttm_liq,
            "tetos": tetos,
            "dys": dys,
            "divs_por_ano": divs_por_ano,
            "v_graham": v_graham,
            "m_seg_graham": m_seg_graham,
            "ver_fund": ver_fund,
            "hist_1y": hist_1y,
            "hist_1h_dt": hist_1h_dt,
            "cagr_5y": cagr_5y,
            "chowder_score": chowder,
            "fair_value_gordon": fair_gordon,
            "beta": beta,
            "vol_30d": vol_30d,
            "vol_90d": vol_90d,
            "vol_1y": vol_1y,
            "class_vol": class_vol,
            "niveis_compra": niveis,
            "alocacao_nivel": aloc,
            "simulacao_renda": simulacao,
            "capital_conta": capital_conta,
            "peg": peg,
            "ev_ebitda": ev_ebitda,
            "fcf_yield": fcf_yield
        }
        
        return tabela, analise
    except Exception as e:
        logging.error(f"Erro em buscar_dados_ticker: {e}")
        return None, None

@st.cache_data(ttl=3600, show_spinner=False)
def buscar_payout_completo(ticker, mercado):
    res = {"payout_ttm": None, "payout_ultimo_ano": None, "payout_medio_4y": None, "dpa_4y": None, "historico": {}}
    try:
        sigla = sigla_busca_yfinance(ticker, mercado)
        asset = yf.Ticker(sigla)
        info = asset.info or {}
        pt = info.get("payoutRatio", None)
        res["payout_ttm"] = float(pt) * 100 if pt is not None else None
        divs = asset.dividends
        dpa_ano = pd.Series(dtype=float)
        if divs is not None and not divs.empty:
            if getattr(divs.index, "tz", None) is not None:
                divs = divs.copy(); divs.index = divs.index.tz_convert("UTC").tz_localize(None)
            dpa_ano = divs.resample("YE").sum()
            ano_atual = pd.Timestamp.now().year
            cheios = dpa_ano.iloc[:-1] if (len(dpa_ano) > 1 and dpa_ano.index[-1].year == ano_atual) else dpa_ano
            if not cheios.empty:
                res["dpa_4y"] = float(cheios.tail(4).mean()) if len(cheios) >= 4 else float(cheios.mean())
        eps_ano = pd.Series(dtype=float)
        try:
            fin = asset.income_stmt
            if fin is not None and not fin.empty:
                for label in ["Diluted EPS", "Basic EPS"]:
                    if label in fin.index:
                        row = fin.loc[label].dropna()
                        row.index = pd.to_datetime(row.index).year
                        eps_ano = row.groupby(row.index).last()
                        break
        except Exception: pass
        if not dpa_ano.empty and not eps_ano.empty:
            anos = sorted([a for a in set(dpa_ano.index.year) & set(eps_ano.index)
                         if a < pd.Timestamp.now().year], reverse=True)
            hist = {}
            for a_ in anos[:6]:
                e = float(eps_ano.loc[a_]); d = float(dpa_ano[dpa_ano.index.year == a_].sum())
                if e > 0: hist[a_] = round(d / e * 100, 1)
            res["historico"] = hist
            vals = list(hist.values())
            if vals:
                res["payout_ultimo_ano"] = vals[0]
                res["payout_medio_4y"] = round(sum(vals[:4]) / len(vals[:4]), 1)
    except Exception: pass
    return res

def enriquecer_top10(top10):
    def _fetch(e):
        try:
            info = buscar_info_ativo(sigla_busca_yfinance(e["ticker"], e["mercado"]))
            e["payout_ttm"] = info.get("payoutRatio", 0) * 100 if info.get("payoutRatio") else None
            e["dpa_medio_4y"] = info.get("dividendRate", 0)
        except:
            e["payout_ttm"] = None
            e["dpa_medio_4y"] = None
    
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(_fetch, top10))

def _buscar_payout_paralelo(pares):
    if not pares: return []
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(lambda p: buscar_payout_completo(p[0], p[1]), pares))

@st.cache_data(ttl=3600, show_spinner=False)
def analisar_payout_dpa(sigla, mercado):
    r = {"sigla": sigla, "mercado": mercado}
    try:
        asset = yf.Ticker(sigla)
        info = asset.info or {}
        roe = info.get("returnOnEquity", None)
        r["roe"] = float(roe) * 100 if roe is not None else None
        
        hist = buscar_dados_inteligente(sigla, periodo="5y", intervalo="1d")
        if hist is None or hist.empty: return None
        
        r["preco"] = float(hist["Close"].iloc[-1])
        r["min_52w"] = float(hist["Low"].tail(252).min())
        r["max_52w"] = float(hist["High"].tail(252).max())
        ano_atual = pd.Timestamp.now().year
        mins = hist["Low"].resample("YE").min()
        r["mins_anuais"] = {ts.year: float(v) for ts, v in mins.items()}
        cheios_min = [v for a, v in sorted(r["mins_anuais"].items()) if a < ano_atual]
        r["min_media_4y"] = float(np.mean(cheios_min[-4:])) if cheios_min else None
        
        try:
            divs = asset.dividends
        except Exception:
            divs = pd.Series(dtype=float)
            
        if divs is None or divs.empty: return None
        if getattr(divs.index, "tz", None) is not None:
            divs = divs.copy(); divs.index = divs.index.tz_convert("UTC").tz_localize(None)
        dpa_ano = divs.resample("YE").sum()
        cheios = dpa_ano.iloc[:-1] if (len(dpa_ano) > 1 and dpa_ano.index[-1].year == ano_atual) else dpa_ano
        r["dpa_este_ano"] = float(divs[divs.index.year == ano_atual].sum())
        r["dpa_ttm"] = float(divs[divs.index >= pd.Timestamp.now() - pd.DateOffset(years=1)].sum())
        r["dpa_4y"] = float(cheios.tail(4).mean()) if len(cheios) >= 1 else 0.0
        r["dpa_proj"] = float(info.get("dividendRate", 0) or 0) or r["dpa_ttm"]
        eps_ano = pd.Series(dtype=float)
        try:
            fin = asset.income_stmt
            if fin is not None and not fin.empty:
                for label in ["Diluted EPS", "Basic EPS"]:
                    if label in fin.index:
                        row_ = fin.loc[label].dropna()
                        row_.index = pd.to_datetime(row_.index).year
                        eps_ano = row_.groupby(row_.index).last()
                        break
        except Exception: pass
        payouts = {}
        for ts in cheios.index:
            ano = ts.year
            e = float(eps_ano.loc[ano]) if ano in eps_ano.index else np.nan
            d = float(cheios.loc[ts])
            if e and e > 0 and d > 0: payouts[ano] = d / e * 100
        r["payout_4y"] = float(np.mean(list(dict(sorted(payouts.items())).values())[-4:])) if payouts else None
        pt = info.get("payoutRatio", None)
        r["payout_atual"] = float(pt) * 100 if pt is not None else None
        eps_ttm = info.get("trailingEps", 0) or 0
        if r["payout_atual"] is None and eps_ttm > 0:
            r["payout_atual"] = r["dpa_ttm"] / eps_ttm * 100
        dy_bazin = DY_BAZIN_BR if mercado == "BR" else DY_BAZIN_US
        r["dy_bazin"] = dy_bazin
        r["teto_4y"] = r["dpa_4y"] / dy_bazin if r["dpa_4y"] > 0 else None
        r["teto_proj"] = r["dpa_proj"] / dy_bazin if r["dpa_proj"] > 0 else None
        r["margem_teto_4y"] = (r["teto_4y"] - r["preco"]) / r["preco"] * 100 if r["teto_4y"] else None
        r["margem_teto_proj"] = (r["teto_proj"] - r["preco"]) / r["preco"] * 100 if r["teto_proj"] else None
        r["abaixo_teto"] = bool(r["preco"] <= r["teto_proj"]) if r["teto_proj"] else False
        r["dy_proj"] = r["dpa_proj"] / r["preco"] * 100 if r["preco"] > 0 else 0.0
        r["cresc_dpa"] = (r["dpa_proj"] / r["dpa_4y"] - 1) * 100 if r["dpa_4y"] > 0 else 0.0
        rng_ = r["max_52w"] - r["min_52w"]
        r["pos_range"] = (r["preco"] - r["min_52w"]) / rng_ * 100 if rng_ > 0 else 50.0
        r["delta_payout"] = (r["payout_atual"] - r["payout_4y"]) if (r["payout_atual"] and r["payout_4y"]) else None
        r["dist_min_atual"] = (r["preco"] / r["min_52w"] - 1) * 100 if r["min_52w"] else None
        r["dist_min_4y"] = (r["preco"] / r["min_media_4y"] - 1) * 100 if r["min_media_4y"] else None
    except Exception:
        return None
    return r

def score_payout(r):
    s = 0.0
    roe = r.get("roe")
    if roe is not None:
        if roe >= 15: s += 20
        elif roe >= ROE_MIN_PREMIUM: s += 15
        elif roe >= 8: s += 8
        else: s -= 10
    pa = r.get("payout_atual")
    if pa:
        if pa <= PAYOUT_MAX_PREMIUM: s += 25
        elif pa <= 90: s += 15
        elif pa <= 100: s += 5
        else: s -= 25
    s += min(max(r.get("dy_proj", 0), 0), 10) * 1.5
    m = r.get("margem_teto_proj")
    if m is not None:
        if m >= 25: s += 20
        elif m >= 10: s += 15
        elif m >= 0: s += 10
        else: s -= 15
    d = r.get("delta_payout")
    if d is not None:
        if d <= 0: s += 10
        elif d <= 10: s += 5
        elif d > 25: s -= 15
    s += max(min(r.get("cresc_dpa", 0), 15), -15)
    dm = r.get("dist_min_4y")
    if dm is not None:
        if dm <= 5: s += 10
        elif dm <= 15: s += 6
        elif dm <= 30: s += 2
    return round(max(s, 0), 1)

def veredito_payout(r):
    roe = r.get("roe"); pa = r.get("payout_atual") or 0
    d = r.get("delta_payout"); g = r.get("cresc_dpa", 0)
    premium = (roe is not None and roe >= ROE_MIN_PREMIUM and pa <= PAYOUT_MAX_PREMIUM)
    if pa > 100 or (d is not None and d > 25): base = "🚨 RISCO DE CORTE"
    elif pa > 90: base = "⚠️ ALERTA"
    elif premium and g > 5: base = "🏆 PREMIUM CRESCENDO"
    elif premium: base = "✅ PREMIUM"
    elif roe is not None and roe >= ROE_MIN_PREMIUM and pa <= 80: base = "🟢 QUALIDADE"
    elif pa <= 80: base = "🟡 ACEITÁVEL"
    else: base = "⚪ NEUTRO"
    m = r.get("margem_teto_proj")
    teto = " | ✅ ABAIXO DO TETO" if (m is not None and m >= 0) else " | ❌ ACIMA DO TETO"
    return base + teto

@st.cache_data(ttl=1800, show_spinner=False)
def garimpo_minimas(mercado_filtro):
    resultados = []
    alvos = [(sigla_busca_yfinance(e['ticker'], e['mercado']), e['ticker'], e['mercado'], e['dpa_projetivo'], e['preco_teto'], e['categoria'])
        for e in EMPRESAS_LISTA_TODAS if (not mercado_filtro or e['mercado'] == mercado_filtro) and e['preco'] > 0 and e['dy_projetivo'] > 0]
    for i in range(0, len(alvos), 50):
        lote_info = alvos[i:i + 50]; lote = [t[0] for t in lote_info]
        try: dados = yf.download(lote, period="1y", interval="1d", group_by='ticker', progress=False, threads=True)
        except Exception: continue
        for t, tk, mk, dpa_local, teto_local, cat in lote_info:
            try:
                if isinstance(dados.columns, pd.MultiIndex):
                    if t not in dados.columns.get_level_values(0): continue
                    hist = dados[t]
                else: hist = dados
                if hist.empty or 'Close' not in hist.columns: continue
                hist = hist.dropna(subset=['Low', 'Close', 'High'])
                if len(hist) < 20: continue
                mn52 = float(hist['Low'].min()); mx52 = float(hist['High'].max()); pc = float(hist['Close'].iloc[-1])
                delta = hist['Close'].diff()
                ganho = delta.where(delta > 0, 0.0).rolling(14).mean().iloc[-1]
                perda = (-delta.where(delta < 0, 0.0)).rolling(14).mean().iloc[-1]
                rsi = 100 - (100 / (1 + ganho / perda)) if perda and perda > 0 else 100.0
                if pd.isna(rsi): rsi = 50.0
                draw = ((pc - mx52) / mx52) * 100 if mx52 > 0 else 0.0
                yld = (dpa_local / pc * 100) if pc > 0 and dpa_local > 0 else 0.0
                dist = ((pc - mn52) / mn52) * 100 if mn52 > 0 else 0.0
                score = dist + (rsi / 2) - (yld * 2)
                if dist < 2.0 and rsi < 40: status = "NO FUNDO"
                elif dist < 5.0 or rsi < 35: status = "PRÓX. FUNDO"
                elif dist < 15.0 and rsi < 50: status = "RECUPERANDO"
                elif draw < -40: status = "EM QUEDA"
                else: status = "ESTÁVEL"
                resultados.append({'Ticker': tk, 'Mercado': mk, 'Categoria': cat, 'Status': status, 'Preço': round(pc, 2),
                    'Mín 52w': round(mn52, 2), 'Dist Mín %': round(dist, 1), 'Draw ATH %': round(draw, 1), 'RSI': round(rsi, 1),
                    'Yield %': round(yld, 2), 'Teto': teto_local, 'Abaixo Teto': pc <= teto_local if teto_local > 0 else False, 'Score': round(score, 1)})
            except Exception: continue
    resultados.sort(key=lambda x: x['Score'])
    top20 = resultados[:20]
    pares = [(r['Ticker'], r['Mercado']) for r in top20]
    outs = _buscar_payout_paralelo(pares)
    for r, o in zip(top20, outs):
        r['Payout Atual %'] = o["payout_ttm"]
        r['Payout Méd 4y %'] = o["payout_medio_4y"]
    return top20

def _sanear_nome_sheet(nome):
    nome = re.sub(r'[\\/*?\[\]:]', '', str(nome))
    return (nome[:31] or "Sheet")

def botao_relatorio(key, nome_arquivo, titulo, linhas, df_extra=None):
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine='openpyxl') as w:
        pd.DataFrame({"Relatorio": [titulo] + list(linhas)}).to_excel(w, sheet_name=_sanear_nome_sheet(titulo), index=False)
        if df_extra is not None: df_extra.to_excel(w, sheet_name="Dados", index=False)
    st.download_button("📊 Baixar relatório (Excel)", out.getvalue(), f"{nome_arquivo}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=key)

def _melhor_combo(cands, orc):
    melhor = None
    for k in (3, 2, 1):
        if len(cands) < k: continue
        for combo in combinations(range(len(cands)), k):
            parte = orc / k; ok = True; inv = 0.0; rend = 0.0; det = []
            for i in combo:
                c = cands[i]; p = c['preco']
                if p <= 0 or parte < p: ok = False; break
                q = int(parte // p)
                if q < 1: ok = False; break
                inv += q * p; rend += q * p * c['dy'] / 100; det.append(f"{q}x {c['ticker']}")
            if ok and inv > 0 and (melhor is None or rend > melhor['rend']): melhor = {'rend': rend, 'inv': inv, 'det': det}
        if melhor: break
    return melhor

def comentario_analista(lista, moeda, titulo, capital_usuario=0):
    cands = [c for c in lista if c.get('preco', 0) > 0 and c.get('dy', 0) > 0][:12]
    if not cands: return None
    tiers = [100, 300, 500, 1000, 2500, 5000]
    cu = int(capital_usuario) if capital_usuario else 0
    if cu >= 50 and cu not in tiers: tiers.append(cu)
    tiers = sorted(tiers)
    L = [f"**{titulo}**"]
    for tier in tiers:
        r = _melhor_combo(cands, tier)
        if not r: continue
        yld = r['rend'] / r['inv'] * 100 if r['inv'] > 0 else 0
        star = "⭐ " if tier == cu else ""
        L.append(f"- {star}**{moeda}{tier:,}**: {' + '.join(r['det'])} → investido {moeda}{r['inv']:,.0f} | renda ~{moeda}{r['rend']:.1f}/ano ({moeda}{r['rend']/12:.1f}/mês) | yield {yld:.1f}%")
    if len(L) == 1: return None
    return "\n".join(L)

def md_radar(a):
    beta = a.get('beta', 0)
    bt = f"{beta:.2f} ({'MUITO DEFENSIVA' if beta < 0.7 else 'DEFENSIVA' if beta < 1.0 else 'NEUTRA' if beta < 1.3 else 'AGRESSIVA'})" if beta > 0 else "N/D"
    vs = 1 if a['vol_1y'] < 15 else 2 if a['vol_1y'] < 30 else 3
    bs = 1 if 0 < beta < 1.0 else 2 if beta < 1.5 else 3
    ps = 1 if a['payout'] < 60 else 2 if a['payout'] < 90 else 3
    r = vs + bs + ps
    cl = "BAIXO RISCO (defensivo)" if r <= 3 else "RISCO MODERADO" if r <= 6 else "ALTO RISCO (especulativo)"
    return (f"- Beta: **{bt}** | Vol 30d: **{a['vol_30d']:.2f}%** | Vol 1y: **{a['vol_1y']:.2f}%** ({a['class_vol']})\n"
        f"- SCORE DE RISCO: **{r}/9** — {cl}")

def md_estrategia(a):
    m = a['moeda']; nc = a['niveis_compra']; al = a['alocacao_nivel']; cap = a.get('capital_conta', 10000)
    L = [f"**Capital disponível:** {m}{cap:,.2f}\n"]
    for nome, kn, kp, em, desc in [("Nível 1 (Agressivo)", 'n1', 'n1_pct', "🟢", "Preço atual -3%"),
        ("Nível 2 (Moderado)", 'n2', 'n2_pct', "🟡", "Próximo da mínima anual/MM200"),
        ("Nível 3 (Conservador)", 'n3', 'n3_pct', "🔴", "Teto Bazin/Graham")]:
        pn = nc[kn]; pct = al[kp]; va = cap * pct / 100; qa = va / pn if pn > 0 else 0
        st_ = "✅ JÁ ATINGIDO" if a['preco'] <= pn else f"⏳ Aguardar recuo de {((a['preco'] - pn) / a['preco'] * 100):+.1f}%"
        L.append(f"- {em} **{nome}**: {m}{pn:.2f} | {pct}% = {m}{va:,.2f} | {qa:.0f} ações — {desc} | {st_}")
    return "\n".join(L)

def md_bear_bull(a):
    m, p = a['moeda'], a['preco']
    cat = EMPRESAS_DICT.get(a['ticker'], {}).get('categoria', '').upper()
    alvo_bull = a['max_52w']
    cagr_otim = min(a['cagr_5y'] + 5.0, CAGR_MAXIMO)
    dpa_bull = a['dpa_proj_ttm_liq'] * (1 + cagr_otim / 100)
    dy_bull = (dpa_bull / alvo_bull * 100) if alvo_bull > 0 else 0
    upside = ((alvo_bull - p) / p * 100) if p > 0 else 0
    L = [f"**CENÁRIO BULL (Expansão de Múltiplos)**",
        f"- Alvo: {m}{alvo_bull:.2f} | Upside: **{upside:+.1f}%**",
        f"- DPA Projetado (CAGR {a['cagr_5y']:.1f}% +5%): {m}{dpa_bull:.4f}",
        f"- DY no Alvo: {dy_bull:.2f}%"]
    alvo_base = a['min_52w']
    if a['sma200'] and a['sma200'] < alvo_base: alvo_base = a['sma200']
    cb, rt = 0, "BAIXO"
    if a['payout'] > 90 or a['divida_ebitda'] > 4.0: rt, cb = "ALTO", 30
    elif a['payout'] > 75 or a['divida_ebitda'] > 3.0: rt, cb = "MODERADO", 15
    cs, aj, tese = 0, 1.0, "Setor genérico (sem choque específico)."
    if cat in ["BANCO"]: cs, aj, tese = 15, 0.95, "BANCO: Choque de Inadimplência (PDD)."
    elif cat in ["MAT", "MLP"]: cs, aj, tese = 25, 0.85, "COMMODITY: Choque de Preço Internacional."
    elif cat in ["ENERGIA", "UTIL"]: cs, aj, tese = 5, 0.95, "ELÉTRICA/UTIL: Choque de Juros."
    elif cat in ["REIT", "BDC"]: cs, aj, tese = 15, 0.90, "REAL ESTATE/BDC: Choque de Vacância."
    elif cat in ["SEGURO"]: cs, aj, tese = 10, 0.95, "SEGURO: Choque de Sinistralidade."
    elif cat in ["CONS", "IND"]: cs, aj, tese = 10, 0.95, "CONSUMO/IND: Choque de Margem e Inflação."
    ct = min(cb + cs, 70)
    dpa_st = a['dpa_proj_ttm_liq'] * (1 - ct / 100)
    alvo_bear = alvo_base * aj
    dy_bear = (dpa_st / alvo_bear * 100) if alvo_bear > 0 else 0
    downside = ((alvo_bear - p) / p * 100) if p > 0 else 0
    L += ["", f"**CENÁRIO BEAR (Estresse + Choque Setorial)**",
        f"- Base: Payout {a['payout']:.0f}% | Dívida/EBITDA {a['divida_ebitda']:.1f}x → Risco {rt} (-{cb}%)",
        f"- Macro: {tese}",
        f"- Suporte Estressado: {m}{alvo_bear:.2f} | Downside: **{downside:+.1f}%**",
        f"- DY no Suporte (DPA cortado {ct}%): {dy_bear:.2f}%", ""]
    assimetria = 99.99 if downside >= 0 else abs(upside / downside)
    L.append(f"**ASSIMETRIA: {assimetria:.2f}x**")
    if assimetria >= 2.5: L.append("🟢 EXCELENTE — Aporte cheio recomendado."); vered = "COMPRA AGRESSIVA"
    elif assimetria >= 1.5: L.append("🟡 BOM — Aporte fracionado (Preço Médio)."); vered = "COMPRA FRACIONADA"
    else: L.append("🔴 RUIM — Aguardar."); vered = "AGUARDAR / HOLD"
    return "\n".join(L), vered

def md_simulador(a, meta):
    m = a['moeda']; sim = a['simulacao_renda']
    if not sim or 'inicial' not in sim: return None
    L = [f"- Meta: {m}{meta:,.2f}/mês | DPA líq: {m}{a['dpa_proj_ttm_liq']:.4f} | CAGR 5y: {a['cagr_5y']:.1f}%",
        f"- INVESTIMENTO INICIAL: **{sim['inicial']['acoes']:,.0f} ações = {m}{sim['inicial']['investimento']:,.2f}**", "",
        "| Ano | Ações | Renda Anual | Renda Mensal |", "|---|---|---|---|"]
    for ano in [1, 3, 5, 10]:
        if ano in sim: s = sim[ano]; L.append(f"| {ano} | {s['acoes']:,.0f} | {m}{s['renda_anual']:,.2f} | {m}{s['renda_mensal']:,.2f} |")
    return "\n".join(L)

def md_parecer_recomendacao(a, vered):
    m, p = a['moeda'], a['preco']
    L = [f"**PARECER CNPI/CFA**",
        f"- Valuation: {'✅ Abaixo dos tetos (Proj: ' + m + format(a['tetos']['proj_liq'], '.2f') + ')' if p <= a['tetos']['proj_liq'] else '❌ Acima dos tetos'}",
        f"- Chowder Score: **{a['chowder_score']:.1f}** (Yield {a['dys']['proj_liq']:.1f}% + CAGR {a['cagr_5y']:.1f}%)" if a['mercado'] == "US" else "",
        f"- ROE: {a['roe']:.1f}% | Payout: {a['payout']:.1f}% | Dívida/EBITDA: {a['divida_ebitda']:.1f}x", "",
        f"**RECOMENDAÇÃO LÓGICA**",
        f"- Macro (1d): {a['status_sma200']}",
        f"- Longo prazo (MDI): {'✅ COMPRAR via MDI' if vered == 'COMPRA AGRESSIVA' else '🟡 MONTAR POSIÇÃO' if vered == 'COMPRA FRACIONADA' else '❌ EVITAR novas compras'}",
        f"- Trader: {'✅ VIÉS COMPRADOR' if a['sma200_1h'] and p >= a['sma200_1h'] else '❌ SEM LONG AGORA'} (entrada {m}{a['p_sup']:.2f} | stop {m}{a['p_stop']:.2f} | alvo {m}{a['p_alvo']:.2f})"]
    return "\n".join([x for x in L if x != ""])

try:
    from motor_ml import ClassificadorDeMercado
    HAS_ML = True
except Exception:
    HAS_ML = False

st.title("Analisador Fundamentalista de Ações")
st.markdown(f"🇧🇷 Brasil (B3) + 🇺🇸 EUA | **Teto Bazin: 🇧 {DY_BAZIN_BR * 100:.0f}% | 🇺🇸 {DY_BAZIN_US * 100:.0f}%** | **PREMIUM: ROE ≥{ROE_MIN_PREMIUM:.0f}% + payout ≤{PAYOUT_MAX_PREMIUM:.0f}%** | Bear & Bull | Opções | Day Trade | ML")

with st.sidebar:
    st.header("Parâmetros")
    mercado = st.selectbox("Mercado", ["BR", "US", "BOTH"])
    capital = st.number_input("Capital", value=10000.0)
    qtd = st.number_input("Quantidade", value=10, step=1)
    meta = st.number_input("Meta Mensal", value=500.0)
    risco_pct = st.number_input("Risco por trade (%)", value=1.0, step=0.1, min_value=0.1, max_value=10.0)
    st.markdown("---")
    st.header("Raio-X")
    ticker_input = st.text_input("Ticker (ex: TAEE11, O, FLO):").upper()
    btn_analisar = st.button("Analisar Ativo", type="primary")

mf = None if mercado == "BOTH" else mercado
aba1, aba2, aba3, aba4, aba5, aba6, aba7, aba8, aba9, aba10 = st.tabs(["Rankings & Garimpo", "Calendário MDI", "Renda Todo Mês", "Raio-X Individual", "Opções", "Minha Carteira", "Comparador", "⚡ Day Trade", "💰 Payout & DPA", "🤖 ML em Tempo Real"])

with aba1:
    st.subheader("TOP 20 — Melhores Tetos de Preço por Setor")
    
    mercado_ranking = st.radio("Selecione o mercado:", ["Todos", "🇷 Brasil (B3)", "🇺🇸 EUA"], horizontal=True)
    setores_disponiveis = ["Todos", "Bancos", "Energia", "Saneamento", "Seguros", "Telecom"]
    setor_selecionado = st.selectbox("Selecione o setor:", setores_disponiveis)
    
    if mercado_ranking == "🇷 Brasil (B3)":
        candidatos_base = [e for e in EMPRESAS_LISTA_TODAS if e["mercado"] == "BR"]
    elif mercado_ranking == "🇺🇸 EUA":
        candidatos_base = [e for e in EMPRESAS_LISTA_TODAS if e["mercado"] == "US"]
    else:
        candidatos_base = EMPRESAS_LISTA_TODAS
    
    if setor_selecionado != "Todos":
        setor_map = {
            "Bancos": ["BANCO", "FIN"],
            "Energia": ["ENERGIA", "UTIL"],
            "Saneamento": ["UTIL", "SANEAMENTO"],
            "Seguros": ["SEGURO"],
            "Telecom": ["TELECOM"]
        }
        setores_alvo = setor_map.get(setor_selecionado, [])
        candidatos_base = [e for e in candidatos_base if any(s in e.get("categoria", "").upper() for s in setores_alvo)]
    
    cand = [dict(e, margem_teto=(e['preco_teto'] - e['preco']) / e['preco'] * 100) 
            for e in candidatos_base if e['preco'] > 0 and 0 < e['dy_projetivo'] <= DY_MAX_SANIDADE]
    
    top20 = sorted(cand, key=lambda x: x['margem_teto'], reverse=True)[:20]
    
    if st.checkbox("🔎 Enriquecer com Payout (atual + méd 4y) e DPA real (Yahoo — ~3s)"):
        with st.spinner("Consultando Yahoo Finance..."):
            enriquecer_top10(top20)
    else:
        for e in top20:
            e.setdefault('dpa_medio_4y', None)
            e.setdefault('payout_ttm', None)
            e.setdefault('payout_medio_4y', None)

    for e in top20:
        if 'freq_label' not in e or e['freq_label'] is None:
            e['freq_label'] = e.get('frequencia', 'N/D')
        # Garante todas as chaves necessárias
        e.setdefault('ticker', 'N/D')
        e.setdefault('empresa', 'N/D')
        e.setdefault('categoria', 'N/D')
        e.setdefault('preco', 0.0)
        e.setdefault('preco_teto', 0.0)
        e.setdefault('margem_teto', 0.0)
        e.setdefault('dy_projetivo', 0.0)
        e.setdefault('dpa_medio_4y', None)
        e.setdefault('payout_ttm', None)
        e.setdefault('payout_medio_4y', None)

    try:
        df_top20 = pd.DataFrame(top20)[['ticker', 'empresa', 'categoria', 'preco', 'preco_teto', 
                                     'margem_teto', 'dy_projetivo', 'dpa_medio_4y', 
                                     'payout_ttm', 'payout_medio_4y', 'freq_label']].copy()

        df_top20['payout_ttm'] = df_top20['payout_ttm'].apply(_fmt_payout)
        df_top20['payout_medio_4y'] = df_top20['payout_medio_4y'].apply(_fmt_payout)
        df_top20['dpa_medio_4y'] = df_top20['dpa_medio_4y'].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "—")
        
        st.dataframe(df_top20.rename(columns={
            'ticker': 'Ticker', 'empresa': 'Empresa', 'categoria': 'Categoria',
            'preco': 'Preço', 'preco_teto': 'Teto', 'margem_teto': 'Margem %',
            'dy_projetivo': 'DY %', 'dpa_medio_4y': 'DPA Méd 4y (real)',
            'payout_ttm': 'Payout Atual (%)', 'payout_medio_4y': 'Payout Méd 4y (%)',
            'freq_label': 'Freq'
        }), width='stretch', hide_index=True)
        
        st.caption(" **Payout Atual** = TTM | **Payout Méd 4y** = média 4 anos. < 60% saudável | 60–90% alerta ️ | > 100% 🚨.")
        
        st.markdown("### Comentário do Analista — Top 20 Setorial")
        for mk_, moi_ in (("BR", "R$"), ("US", "$")):
            sub = [{'ticker': e['ticker'], 'preco': e['preco'], 'dy': e['dy_projetivo']} for e in top20 if e['mercado'] == mk_]
            txt = comentario_analista(sub, moi_, f"Carteiras sugeridas ({setor_selecionado})", capital)
            if txt: st.markdown(txt)
        
        botao_relatorio("rel_rank", "relatorio_rankings", f"Rankings {setor_selecionado} — Relatório",
                        [f"{e['ticker']}: teto {e['preco_teto']} | margem {e['margem_teto']:.1f}%" for e in top20], pd.DataFrame(top20))
    except Exception as ex:
        st.error(f"Erro ao processar dados: {ex}")
        st.write("Debug - Primeiros itens do top20:", top20[:2] if top20 else "Lista vazia")
    
    st.markdown("---")
    st.subheader("GARIMPO DE MÍNIMAS (Top 20 próximas da mínima anual)")
    
    if st.button("Escanear mínimas agora (pode levar ~1 min)"):
        with st.spinner("Escaneando 52 semanas + payout atual/médio..."):
            st.session_state['garimpo'] = garimpo_minimas(mf)
    
    if 'garimpo' in st.session_state and st.session_state['garimpo']:
        df_garimpo = pd.DataFrame(st.session_state['garimpo']).copy()
        df_garimpo['Payout Atual %'] = df_garimpo['Payout Atual %'].apply(_fmt_payout)
        df_garimpo['Payout Méd 4y %'] = df_garimpo['Payout Méd 4y %'].apply(_fmt_payout)
        
        colunas_garimpo = ['Ticker', 'Mercado', 'Categoria', 'Status', 'Preço', 'Mín 52w',
                          'Dist Mín %', 'Draw ATH %', 'RSI', 'Yield %', 'Payout Atual %',
                          'Payout Méd 4y %', 'Teto', 'Abaixo Teto', 'Score']
        colunas_garimpo = [c for c in colunas_garimpo if c in df_garimpo.columns]
        
        st.dataframe(df_garimpo[colunas_garimpo], width='stretch', hide_index=True)
        st.caption("💡 **Payout Atual** = TTM | **Payout Méd 4y** = média de 4 anos.")
        
        st.markdown("### Comentário do Analista — Garimpo de Mínimas")
        for mk_, moi_ in (("BR", "R$"), ("US", "$")):
            sub = [{'ticker': r['Ticker'], 'preco': r['Preço'], 'dy': r['Yield %']} for r in st.session_state['garimpo'] if r.get('Mercado') == mk_]
            txt = comentario_analista(sub, moi_, "Carteiras sugeridas", capital)
            if txt: st.markdown(txt)
        
        botao_relatorio("rel_garimpo", "relatorio_garimpo", "Garimpo de Mínimas — Relatório", [], df_garimpo)   
        
with aba2:
    st.subheader("RESUMO MDI — pagamentos por mês")
    cal = calendario_mdi(mf)
    counts = [len(cal[m]) for m in MESES_ANO]
    tops = [f"{cal[m][0]['ticker']} ({cal[m][0]['dy_projetivo']:.1f}%)" if cal[m] else "" for m in MESES_ANO]
    fig = go.Figure(go.Bar(x=MESES_ANO, y=counts, marker_color='teal', text=[str(c) for c in counts], textposition='outside'))
    fig.update_layout(height=380, template='plotly_white')
    st.plotly_chart(fig, width='stretch')
    mensais = {e['ticker'] for m in cal for e in cal[m] if e.get('frequencia') == 'M'}
    freqs = {e['ticker'] for m in cal for e in cal[m] if e.get('frequencia') in ('B', 'T', 'T1', 'T2', 'T3')}
    mods = {e['ticker'] for m in cal for e in cal[m] if e.get('frequencia') not in ('M', 'B', 'T', 'T1', 'T2', 'T3')}
    c1, c2, c3 = st.columns(3)
    c1.metric("Pagadoras MENSAL", len(mensais)); c2.metric("FREQUENTES (B/T)", len(freqs)); c3.metric("MODERADAS (S/A)", len(mods))
    for mes in MESES_ANO:
        with st.expander(f"{mes} — {len(cal[mes])} pagamento(s)" + (f" | TOP: {tops[MESES_ANO.index(mes)]}" if tops[MESES_ANO.index(mes)] else "")):
            if cal[mes]:
                st.dataframe(pd.DataFrame(cal[mes])[['ticker', 'empresa', 'preco', 'dy_projetivo', 'freq_label', 'categoria']]
                    .rename(columns={'ticker': 'Ticker', 'empresa': 'Empresa', 'preco': 'Preço', 'dy_projetivo': 'DY Proj %', 'freq_label': 'Freq', 'categoria': 'Categoria'}), width='stretch', hide_index=True)
    botao_relatorio("rel_mdi", "relatorio_calendario_mdi", "Calendário MDI — Relatório",
        [f"{mes}: {len(cal[mes])} pagamentos | TOP {tops[MESES_ANO.index(mes)] or '-'}" for mes in MESES_ANO])

with aba3:
    st.subheader('CARTEIRA "RENDA TODO MÊS" — Top 3 por mês')
    medias = []; lin_r = []
    for mes in MESES_ANO:
        lista = cal[mes][:3]
        if not lista: continue
        medias.append(sum(e['dy_projetivo'] for e in lista) / len(lista))
        lin_r.append(f"{mes}: " + ", ".join(f"{e['ticker']} ({e['dy_projetivo']:.1f}%)" for e in lista))
        with st.expander(f"{mes} — Top {len(lista)} | DY médio: {medias[-1]:.2f}%"):
            st.dataframe(pd.DataFrame(lista)[['ticker', 'empresa', 'dy_projetivo', 'dpa_projetivo', 'freq_label']]
                .rename(columns={'ticker': 'Ticker', 'empresa': 'Empresa', 'dy_projetivo': 'DY %', 'dpa_projetivo': 'DPA proj', 'freq_label': 'Freq'}), width='stretch', hide_index=True)
    if medias: st.success(f"🎯 DY MÉDIO DA CARTEIRA: {sum(medias) / len(medias):.2f}%")
    botao_relatorio("rel_renda", "relatorio_renda_todo_mes", "Renda Todo Mês — Relatório", lin_r)

with aba4:
    if btn_analisar and ticker_input:
        local = EMPRESAS_DICT.get(ticker_input)
        mk = local['mercado'] if local else ("BR" if any(c.isdigit() for c in ticker_input) else "US")
        sigla = sigla_busca_yfinance(ticker_input, mk)
        
        cache_key = f"raiox_{sigla}"
        if cache_key not in st.session_state:
            with st.spinner(f"Processando {sigla}..."):
                tb, a = buscar_dados_ticker(sigla, capital, qtd, capital * RISCO_PCT_PADRAO, meta)
            st.session_state[cache_key] = (tb, a)
        else:
            tb, a = st.session_state[cache_key]

        if a:
            st.subheader(f"{a['ticker']} — {a['moeda']}{a['preco']:.2f} | {a['ver_dt']}")
            st.dataframe(pd.DataFrame([tb]), width='stretch', hide_index=True)
            
            vered = "AGUARDAR / HOLD"
            
            if not a['is_future']:
                c1, c2 = st.columns(2)
                with c1:
                    with st.expander("RADAR DE VOLATILIDADE", expanded=True): 
                        st.markdown(md_radar(a))
                    with st.expander("ESTRATÉGIA DE COMPRA ESCALONADA", expanded=True): 
                        st.markdown(md_estrategia(a))
                    with st.expander("ASSIMETRIA BEAR & BULL", expanded=True):
                        bear_bull_result = md_bear_bull(a)
                        if bear_bull_result:
                            txt, vered = bear_bull_result
                            st.markdown(txt)
                with c2:
                    sm = md_simulador(a, meta)
                    if sm:
                        with st.expander("SIMULADOR DE RENDA PASSIVA", expanded=True): 
                            st.markdown(sm)
                    with st.expander("PARECER CNPI/CFA + RECOMENDAÇÃO", expanded=True): 
                        st.markdown(md_parecer_recomendacao(a, vered))
                    
                    cc = covered_call_sugerida(sigla, a['preco'])
                    if not cc: 
                        cc = covered_call_simulada(sigla, a['preco'], a['vol_1y'] if a['vol_1y'] > 0 else 25.0)
                    
                    if cc:
                        with st.expander("COVERED CALL SUGERIDA (Renda Extra)", expanded=True):
                            aviso = "- ⚠️ Sem cadeia real no Yahoo — prêmio **estimado via Black-Scholes** com HV.\n" if cc.get('sim') else ""
                            st.markdown(aviso + f"- Vencimento: **{cc['venc']}** ({cc['dte']} dias)\n"
                                f"- Strike OTM: **{a['moeda']}{cc['strike']:.2f}**\n"
                                f"- Prêmio: **{a['moeda']}{cc['premio']:.2f}** ({cc['rend_pct']:.2f}%)\n"
                                f"- Renda anualizada do prêmio: **{cc['rend_ano']:.2f}%**\n"
                                f"- **DY AJUSTADO** (DY líq + prêmio): **{a['dys']['proj_liq'] + cc['rend_ano']:.2f}%**")
            
            st.markdown("---")
            
            f1 = graf_preco_tetos(a)
            if f1: st.plotly_chart(f1, width='stretch')
            f2 = graf_dpa_anual(a)
            if f2: st.plotly_chart(f2, width='stretch')
            
            g1, g2 = st.columns(2)
            with g1:
                f3 = graf_macro(a)
                if f3: st.plotly_chart(f3, width='stretch')
                f4 = graf_volatilidade(a)
                if f4: st.plotly_chart(f4, width='stretch')
            with g2:
                f5 = graf_qualidade(a)
                if f5: st.plotly_chart(f5, width='stretch')
                f6 = graf_fundamentos(a)
                if f6: st.plotly_chart(f6, width='stretch')
            
            f8 = graf_simulacao(a, meta)
            if f8: st.plotly_chart(f8, width='stretch')
            
            out = io.BytesIO()
            try:
                with pd.ExcelWriter(out, engine='openpyxl') as w:
                    pd.DataFrame([tb]).T.to_excel(w, sheet_name="KPIs", header=False)
                    
                    txt_radar = (md_radar(a) or "")
                    txt_estrat = (md_estrategia(a) or "")
                    txt_bear_bull = (md_bear_bull(a)[0] if md_bear_bull(a) else "")
                    txt_parecer = (md_parecer_recomendacao(a, vered) or "")
                    
                    relatorio_linhas = [f"{a['ticker']} — Relatório Fundamentalista"] + \
                                       txt_radar.splitlines() + \
                                       txt_estrat.splitlines() + \
                                       txt_bear_bull.splitlines() + \
                                       txt_parecer.splitlines()
                                       
                    pd.DataFrame({"Relatorio": relatorio_linhas}).to_excel(w, sheet_name="Analise", index=False)
                
                st.download_button(
                    "📊 Baixar Excel (.xlsx)",
                    out.getvalue(),
                    f"Relatorio_{a['ticker']}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="xl_raiox"
                )
            except Exception as e:
                st.error(f"Erro ao gerar relatório Excel: {e}")
                
        else: 
            st.error(f"❌ Não foi possível carregar {sigla}. Verifique se o ticker está correto.")
            
    else: 
        st.info("👈 Digite um ticker na barra lateral e clique em 'Analisar Ativo'.")

with aba5:
    st.subheader("CENTRAL DE OPÇÕES")
    tick_op = st.text_input("Ticker para opções", value=ticker_input if ticker_input else "AAPL").upper()
    sigla_op = sigla_busca_yfinance(tick_op, "BR" if any(c.isdigit() for c in tick_op) else "US")
    with st.spinner("Carregando opções..."):
        vencs = buscar_cadeia_opcoes(sigla_op)
        spot = spot_atual(sigla_op)
        ivm = metricas_iv(sigla_op)
    if not spot: st.info("❌ Não foi possível obter o preço deste ticker.")
    else:
        r_base = 0.105 if sigla_op.endswith(".SA") else 0.045
        vol_base = (ivm['hv30'] if ivm and ivm['hv30'] > 0 else 25.0)
        modo_sim = not vencs
        lista_venc = vencs if vencs else ["Simulado 30d (Black-Scholes)"]
        if ivm:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Preço à vista", f"{spot:.2f}")
            m2.metric("IV ATM", f"{ivm['iv_atm']:.1f}%" if ivm['iv_atm'] else f"~{vol_base:.1f}% (HV)")
            m3.metric("IV Rank", f"{ivm['iv_rank']:.0f}/100" if ivm['iv_rank'] is not None else "N/D")
            m4.metric("IV Percentil", f"{ivm['iv_pct']:.0f}%" if ivm['iv_pct'] is not None else "N/D")
            m5.metric("HV 30d", f"{ivm['hv30']:.1f}%")
            if ivm['iv_rank'] is not None:
                st.caption(f"HV 52w: mín {ivm['hv_min']:.1f}% | máx {ivm['hv_max']:.1f}% → "
                    f"{'opções CARAS (viés vendedor)' if ivm['iv_rank'] >= 50 else 'opções BARATAS (viés comprador)'}")
            else: st.caption(f"HV 52w: mín {ivm['hv_min']:.1f}% | máx {ivm['hv_max']:.1f}%")
        venc = st.selectbox("Vencimento", lista_venc)
        if modo_sim:
            st.warning("⚠️ O Yahoo Finance não fornece cadeia real de opções para este ticker. Exibindo cadeia **SIMULADA** via Black-Scholes com HV30 + smile de volatilidade.")
            calls, puts = chain_sintetica(spot, vol_base, r_base)
        else: calls, puts = buscar_chain_data(sigla_op, venc)
        if calls is None or calls.empty: st.info("Cadeia vazia para este vencimento.")
        else:
            lo, hi = spot * 0.9, spot * 1.1
            cf = calls[(calls["strike"] >= lo) & (calls["strike"] <= hi)]
            pf = puts[(puts["strike"] >= lo) & (puts["strike"] <= hi)]
            cols_op = ["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility", "inTheMoney"]
            cA, cB = st.columns(2)
            cA.markdown("**CALLS (±10% do preço)**")
            cA.dataframe(cf[cols_op] if not cf.empty else cf, width='stretch', hide_index=True)
            cB.markdown("**PUTS (±10% do preço)**")
            cB.dataframe(pf[cols_op] if not pf.empty else pf, width='stretch', hide_index=True)
            st.markdown("---")
            st.subheader("Calculadora Black-Scholes")
            gA, gB, gC = st.columns(3)
            tipo_sel = gA.selectbox("Tipo", ["call", "put"])
            df_sel = calls if tipo_sel == "call" else puts
            strikes_sel = sorted([float(k) for k in df_sel["strike"].unique()])
            Ksel = gB.selectbox("Strike", strikes_sel, index=min(range(len(strikes_sel)), key=lambda i: abs(strikes_sel[i] - spot)))
            row_sel = df_sel[df_sel["strike"] == Ksel]
            iv_sel = float(row_sel.iloc[0]["impliedVolatility"]) if not row_sel.empty else vol_base / 100
            T_sel = max((pd.Timestamp(venc) - pd.Timestamp.now()).days, 0) / 365 if not modo_sim else 30 / 365
            teor = black_scholes(spot, Ksel, T_sel, r_base, iv_sel, tipo_sel)
            merc = _prem(df_sel, Ksel)
            gC.metric("Preço teórico", f"{teor:.2f}", delta=f"mercado: {merc:.2f}")
            greg = gregas_opcao(spot, Ksel, T_sel, r_base, iv_sel, tipo_sel)
            st.markdown(f"- IV usada: **{iv_sel * 100:.1f}%** | DTE: **{int(T_sel * 365)} dias** | r: **{r_base * 100:.1f}%**\n"
                f"- **Delta:** {greg['delta']:.2f} | **Gamma:** {greg['gamma']:.4f} | **Theta/dia:** {greg['theta']:.4f} | "
                f"**Vega:** {greg['vega']:.4f} | **Rho:** {greg['rho']:.4f}")
            st.markdown("---")
            st.subheader("Estratégias & Payoff")
            nome_est = st.selectbox("Estratégia", ["Covered Call", "Cash-Secured Put", "Trava de Alta (Bull Call Spread)",
                "Trava de Baixa (Bear Put Spread)", "Straddle Comprado", "Iron Condor"])
            legs, desc = montar_estrategia(nome_est, calls, puts, spot)
            if legs:
                figp, strp, valsp = graf_payoff(legs, spot, nome_est)
                st.markdown(f"**{nome_est}** — {desc}")
                st.plotly_chart(figp, width='stretch')
                bes = _breakevens(strp, valsp)
                bp_txt = ", ".join(f"{b:.2f}" for b in bes) if bes else "N/A"
                st.markdown(f"- **Lucro máx (no range):** {valsp.max():.2f}\n- **Prejuízo máx (no range):** {valsp.min():.2f}\n- **Breakevens:** {bp_txt}")
                st.markdown("---")
                st.subheader("MAPA DA ESTRATÉGIA")
                prem_txt = []
                for tipo, lado, K, prem in legs:
                    if tipo != "stock" and prem > 0:
                        prem_txt.append(f"- {'Call' if tipo == 'call' else 'Put'} strike **{K:.2f}** → prêmio **{prem:.2f}** ({'você recebe' if lado < 0 else 'você paga'})")
                if prem_txt: st.markdown("\n".join(prem_txt))
                st.plotly_chart(graf_mapa_estrategia(legs, spot, nome_est), width='stretch')
                botao_relatorio("rel_opc", "relatorio_opcoes", f"Opções {tick_op} — Relatório",
                    [f"Fonte: {'Yahoo' if not modo_sim else 'Simulada'} | Vencimento: {venc} | Spot {spot:.2f}",
                     f"Estratégia: {nome_est} | Lucro máx {valsp.max():.2f} | Prejuízo máx {valsp.min():.2f} | BE {bp_txt}"] + prem_txt)

with aba6:
    st.subheader("MINHA CARTEIRA")
    st.caption("Adicione posições (ticker + quantidade) e calcule valor atual, renda e calendário com dados ao vivo.")
    ca, cb, cc = st.columns([3, 1, 1])
    novo_tk = ca.text_input("Ticker", placeholder="TAEE11")
    novo_qt = cb.number_input("Quantidade", min_value=1, step=1, value=100)
    if cc.button("＋ Adicionar posição"):
        tk = novo_tk.strip().upper()
        if tk:
            st.session_state.setdefault('carteira_pos', [])
            st.session_state['carteira_pos'].append((tk, int(novo_qt)))
    pos = st.session_state.get('carteira_pos', [])
    if pos:
        st.markdown("**Posições:** " + " • ".join(f"{t} ×{q}" for t, q in pos))
        c1, c2 = st.columns(2)
        calc = c1.button("Calcular carteira", type="primary", key="btn_calc_cart")
        limpar = c2.button("Limpar posições", key="btn_limpa_cart")
        if limpar:
            st.session_state['carteira_pos'] = []; st.session_state.pop('carteira_calc', None); st.rerun()
        if calc: st.session_state['carteira_calc'] = True
        if st.session_state.get('carteira_calc') and pos:
            rows = []
            for tk, q in pos:
                mk = "BR" if (any(c.isdigit() for c in tk) or tk.endswith('.SA')) else "US"
                d = None
                try:
                    h = buscar_dados_inteligente(sigla_busca_yfinance(tk, mk), periodo="1y", intervalo="1d")
                    if h is not None and not h.empty:
                        spot = float(h['Close'].iloc[-1])
                        asset_temp = yf.Ticker(sigla_busca_yfinance(tk, mk))
                        divs = asset_temp.dividends
                        if divs is None: divs = pd.Series(dtype=float)
                        if not divs.empty and getattr(divs.index, 'tz', None) is not None:
                            divs = divs.copy(); divs.index = divs.index.tz_convert('UTC').tz_localize(None)
                        ttm = float(divs[divs.index >= pd.Timestamp.now() - pd.DateOffset(years=1)].sum())
                        liq = ttm * (1 - IR_JCP_BR * PCT_JCP_ESTIMADO) if mk == "BR" else ttm * (1 - IR_RETIDO_EUA)
                        meses = divs.index.month.value_counts().head(4).sort_index().index.tolist() if not divs.empty else []
                        d = {'spot': spot, 'liq': liq, 'meses': meses}
                except Exception: d = None
                if d and q > 0: rows.append({'tk': tk, 'q': q, 'd': d})
            if rows:
                tot_val = 0.0; tot_renda = 0.0; cal_mes = {i: 0.0 for i in range(1, 13)}; tbl = []; lin_c = []
                for r in rows:
                    v = r['q'] * r['d']['spot']; renda = r['q'] * r['d']['liq']
                    tot_val += v; tot_renda += renda
                    nm = len(r['d']['meses'])
                    for m in r['d']['meses']: cal_mes[m] += renda / nm if nm > 0 else 0
                    tbl.append({'Ticker': r['tk'], 'Qtd': int(r['q']), 'Preço': round(r['d']['spot'], 2), 'Valor atual': round(v, 2), 'Renda/ano': round(renda, 2), 'DY liq %': round(renda / v * 100, 2) if v > 0 else 0.0})
                    lin_c.append(f"{r['tk']}: {int(r['q'])} ações | valor {v:,.2f} | renda/ano {renda:,.2f}")
                st.dataframe(pd.DataFrame(tbl), width='stretch', hide_index=True)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Valor atual", f"R$ {tot_val:,.0f}"); m2.metric("Renda anual", f"R$ {tot_renda:,.0f}")
                m3.metric("Renda mensal", f"R$ {tot_renda / 12:,.0f}"); m4.metric("Meta atingida", f"{(tot_renda / 12) / meta * 100:.0f}%" if meta > 0 else "N/D")
                figc = go.Figure(go.Bar(x=MESES_ANO, y=[cal_mes[i] for i in range(1, 13)], marker_color='teal',
                    text=[f"{cal_mes[i]:,.0f}" for i in range(1, 13)], textposition='outside'))
                figc.update_layout(height=340, template='plotly_white', title=dict(text="<b>Seu calendário de dividendos (R$/mês)</b>", x=0.5))
                st.plotly_chart(figc, width='stretch')
                lin_c.append(f"TOTAL: valor {tot_val:,.2f} | renda/ano {tot_renda:,.2f} | renda/mês {tot_renda / 12:,.2f} | meta {(tot_renda / 12) / meta * 100:.0f}%")
                botao_relatorio("rel_cart", "relatorio_minha_carteira", "Minha Carteira — Relatório", lin_c, pd.DataFrame(tbl))
            else: st.warning("Nenhuma posição válida.")
    else: st.info("Nenhuma posição adicionada ainda.")

with aba7:
    st.subheader("COMPARADOR DE ATIVOS")
    sel = st.multiselect("Escolha até 3 tickers", [e['ticker'] for e in EMPRESAS_LISTA_TODAS], default=['TAEE11', 'O', 'AAPL'], max_selections=3)
    if sel:
        comps = []
        for tk in sel:
            local = EMPRESAS_DICT.get(tk)
            mk = local['mercado'] if local else ("BR" if any(c.isdigit() for c in tk) else "US")
            tbx, ax = buscar_dados_ticker(sigla_busca_yfinance(tk, mk), capital, qtd, capital * RISCO_PCT_PADRAO, meta)
            if ax: comps.append(ax)
        if comps:
            dfc = pd.DataFrame([{'Ticker': a['ticker'], 'DY liq %': round(a['dys']['proj_liq'], 2),
                'Margem teto %': round((a['tetos']['medio_4y'] - a['preco']) / a['preco'] * 100, 1) if a['tetos']['medio_4y'] > 0 else 0.0,
                'ROE %': round(a['roe'], 1), 'Vol 1y %': round(a['vol_1y'], 1)} for a in comps])
            st.dataframe(dfc, width='stretch', hide_index=True)
            figx = go.Figure()
            for col in ['DY liq %', 'Margem teto %', 'ROE %', 'Vol 1y %']:
                figx.add_trace(go.Bar(name=col, x=dfc['Ticker'], y=dfc[col]))
            figx.update_layout(height=420, template='plotly_white', barmode='group', title=dict(text="<b>Comparativo fundamentalista</b>", x=0.5))
            st.plotly_chart(figx, width='stretch')
            botao_relatorio("rel_comp", "relatorio_comparador", "Comparador — Relatório",
                [f"{a['ticker']}: DY liq {a['dys']['proj_liq']:.2f}% | margem teto {((a['tetos']['medio_4y'] - a['preco']) / a['preco'] * 100) if a['tetos']['medio_4y'] > 0 else 0:.1f}% | ROE {a['roe']:.1f}% | vol {a['vol_1y']:.1f}%" for a in comps], dfc)
        else: st.warning("Não foi possível carregar os tickers selecionados.")

with aba8:
    st.subheader("⚡ ANÁLISE DE DAY TRADE")
    st.caption("Indicadores técnicos completos para operações intraday (1h) com gestão de risco automática")
    tick_dt = st.text_input("Ticker para Day Trade", value=ticker_input if ticker_input else "PETR4").upper()
    sigla_dt = sigla_busca_yfinance(tick_dt, "BR" if any(c.isdigit() for c in tick_dt) else "US")
    if st.button("🔍 Carregar Análise Day Trade", type="primary", key="btn_daytrade"):
        with st.spinner(f"Carregando dados de {sigla_dt}..."):
            render_aba_daytrade(sigla_dt, capital, risco_pct)

with aba9:
    st.subheader("💰 PAYOUT & DPA — Teto Bazin (🇧🇷 6% | 🇺🇸 5%) + Mínimas Anuais")
    st.caption("Preço atual vs Teto Bazin • Mínimas: 52w + 4/6 anos • ROE + Payout + DY comparativos")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        filtro_premium = st.checkbox("🏆 Só PREMIUM (ROE≥12% + payout≤70%)", value=False)
    with col2:
        so_teto = st.checkbox("✅ Só ABAIXO do Teto Bazin", value=True)
    with col3:
        roe_min = st.slider("ROE mínimo (%)", 0, 20, 5)
    
    mercado_payout = st.radio("Mercado:", ["Todos", "🇧🇷 Brasil (B3)", "🇺🇸 EUA"], horizontal=True)
    universo = st.radio("Universo:", ["Top 20 Setoriais", "Garimpo de Mínimas", "Lista personalizada", "Base completa"], horizontal=True)
    lista_custom = st.text_input("Tickers (vírgula)", "TAEE11,BBSE3,ITSA4,O,AAPL,JNJ") if universo == "Lista personalizada" else ""
    
    if st.button(" Analisar", type="primary"):
        if mercado_payout == "🇧🇷 Brasil (B3)":
            pares = [(sigla_busca_yfinance(e["ticker"], "BR"), "BR", e["ticker"]) for e in EMPRESAS_LISTA_TODAS if e["mercado"] == "BR"]
        elif mercado_payout == "🇺🇸 EUA":
            pares = [(sigla_busca_yfinance(e["ticker"], "US"), "US", e["ticker"]) for e in EMPRESAS_LISTA_TODAS if e["mercado"] == "US"]
        else:
            pares = [(sigla_busca_yfinance(e["ticker"], e["mercado"]), e["mercado"], e["ticker"]) for e in EMPRESAS_LISTA_TODAS]
        
        if universo == "Top 20 Setoriais":
            setores_prioritarios = ["BANCO", "ENERGIA", "UTIL", "SEGURO", "TELECOM"]
            pares_filtrados = [(s, m, t) for s, m, t in pares if any(setor in EMPRESAS_DICT.get(t, {}).get("categoria", "").upper() for setor in setores_prioritarios)]
            pares = pares_filtrados[:20]
        elif universo == "Garimpo de Mínimas":
            pares = [(sigla_busca_yfinance(r["Ticker"], r["Mercado"]), r["Mercado"], r["Ticker"]) for r in st.session_state.get("garimpo", [])]
        elif universo == "Lista personalizada":
            pares = []
            for t in [x.strip().upper() for x in lista_custom.split(",") if x.strip()]:
                mk = "BR" if any(c.isdigit() for c in t) else "US"
                pares.append((sigla_busca_yfinance(t, mk), mk, t))
        
        if not pares:
            st.warning("Universo vazio.")
        else:
            prog = st.progress(0.0)
            rows = []
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = {ex.submit(analisar_payout_dpa, s, m): (s, m, t) for s, m, t in pares}
                done = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    if res:
                        res["ticker"] = futs[fut][2]
                        for a, v in res["mins_anuais"].items():
                            res[f"min_{a}"] = v
                        rows.append(res)
                    done += 1
                    prog.progress(done / len(futs))
            
            if rows:
                for r_ in rows:
                    r_["score"] = score_payout(r_)
                    r_["veredito"] = veredito_payout(r_)
                
                dfp = pd.DataFrame(rows).sort_values("score", ascending=False)
                st.session_state["payout_analise"] = dfp
                st.session_state["anos_min"] = sorted({a for r_ in rows for a in r_["mins_anuais"]})[-6:]
            else:
                st.error("Sem dados válidos.")
    
    if "payout_analise" in st.session_state:
        dfp = st.session_state["payout_analise"].copy()
        anos = st.session_state.get("anos_min", [])
        
        if filtro_premium:
            dfp = dfp[(dfp["roe"] >= ROE_MIN_PREMIUM) & ((dfp["payout_atual"] <= PAYOUT_MAX_PREMIUM) | dfp["payout_atual"].isna())]
        elif roe_min > 0:
            dfp = dfp[dfp["roe"] >= roe_min]
        
        if so_teto:
            dfp = dfp[dfp["abaixo_teto"] == True]
        
        if dfp.empty:
            st.warning("⚠️ Nenhuma empresa passa nos filtros. Tente reduzir o ROE mínimo ou desmarcar filtros.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Abaixo do Teto Bazin", f"{int(dfp['abaixo_teto'].sum())} de {len(dfp)}")
            
            if not dfp["margem_teto_proj"].dropna().empty:
                bm = dfp.loc[dfp["margem_teto_proj"].idxmax()]
                c2.metric("🏆 Maior margem ao teto", f"{bm['margem_teto_proj']:+.1f}%", bm["ticker"])
            
            bp = dfp[(dfp["payout_atual"].notna()) & (dfp["payout_atual"] <= PAYOUT_MAX_PREMIUM)]
            if not bp.empty:
                b = bp.loc[bp["payout_atual"].idxmax()]
                c3.metric("🏆 Melhor payout ≤70%", f"{b['payout_atual']:.1f}%", b["ticker"])
            
            if not dfp["roe"].dropna().empty:
                br = dfp.loc[dfp["roe"].idxmax()]
                c4.metric("🏆 Maior ROE", f"{br['roe']:.1f}%", br["ticker"])
            
            disp = dfp.copy()
            disp["moeda"] = disp["mercado"].map({"BR": "R$", "US": "$"})
            
            money = ["dpa_este_ano", "dpa_4y", "dpa_proj", "teto_4y", "teto_proj", "min_52w", "preco"] + [f"min_{a}" for a in anos]
            for c in money:
                if c in disp.columns:
                    disp[c] = [f"{m}{v:.2f}" if pd.notna(v) else "—" for m, v in zip(disp["moeda"], disp[c])]
            
            cols = ["ticker", "roe", "payout_atual", "payout_4y", "dpa_este_ano", "dpa_4y", "dpa_proj", "teto_4y", "teto_proj", "margem_teto_proj", "min_52w"] + [f"min_{a}" for a in anos] + ["preco", "dy_proj", "score", "veredito"]
            
            def bg_payout(v):
                if v is None or (isinstance(v, float) and pd.isna(v)): return ""
                try:
                    num = float(str(v).replace('%', '').replace('⚠️', '').replace('🚨', '').strip())
                    return "background-color:#ffcccc" if num > 100 else "background-color:#ffe0b3" if num > 90 else "background-color:#ccffcc" if num <= PAYOUT_MAX_PREMIUM else ""
                except: return ""
            
            def bg_roe(v):
                if v is None or (isinstance(v, float) and pd.isna(v)): return ""
                try:
                    num = float(str(v).replace('%', '').strip())
                    return "background-color:#90EE90" if num >= 15 else "background-color:#ccffcc" if num >= ROE_MIN_PREMIUM else "background-color:#ffe0b3" if num < 8 else ""
                except: return ""
            
            sty = (disp[cols].style
                   .format({"roe": "{:.1f}%", "payout_atual": "{:.1f}%", "payout_4y": "{:.1f}%", "margem_teto_proj": "{:+.1f}%", "dy_proj": "{:.2f}%", "score": "{:.0f}"})
                   .map(bg_payout, subset=["payout_atual", "payout_4y"])
                   .map(bg_roe, subset=["roe"]))
            
            st.dataframe(sty, width="stretch", hide_index=True)
            st.caption("🟩 margem + = preço ABAIXO do teto | 🟥 margem − = acima do teto")
            
            top = dfp.head(20)
            g1, g2 = st.columns(2)
            with g1:
                fig = go.Figure()
                fig.add_trace(go.Bar(name="Preço atual", x=top["ticker"], y=top["preco"], marker_color="royalblue"))
                fig.add_trace(go.Bar(name="Teto Bazin (proj)", x=top["ticker"], y=top["teto_proj"], marker_color="seagreen"))
                fig.update_layout(barmode="group", template="plotly_white", height=420, title=dict(text="<b>Preço atual vs Teto Bazin (Top 20)</b>", x=0.5))
                st.plotly_chart(fig, use_container_width=True)
            
            with g2:
                cores = ["seagreen" if v >= 0 else "crimson" for v in top["margem_teto_proj"]]
                fig = go.Figure(go.Bar(x=top["ticker"], y=top["margem_teto_proj"], marker_color=cores, text=[f"{v:+.0f}%" for v in top["margem_teto_proj"]], textposition="outside"))
                fig.add_hline(y=0, line_color="black")
                fig.update_layout(template="plotly_white", height=420, title=dict(text="<b>Margem até o Teto Bazin (%)</b>", x=0.5))
                st.plotly_chart(fig, use_container_width=True)
            
            z = [[r_["mins_anuais"].get(a) for a in anos] for _, r_ in top.iterrows()]
            fig = go.Figure(go.Heatmap(x=anos, y=top["ticker"], z=z, texttemplate="%{z:.2f}", textfont={"size": 10}, colorscale="RdYlGn_r"))
            fig.update_layout(template="plotly_white", height=420, title=dict(text="<b>Mínimas anuais (últimos 4-6 anos)</b>", x=0.5))
            st.plotly_chart(fig, use_container_width=True)
            
            botao_relatorio("rel_payout", "relatorio_payout_dpa", "Payout & DPA & Teto Bazin — Relatório",
                          [f"{r_['ticker']}: ROE {r_['roe']:.1f}% | payout {r_['payout_atual']:.1f}% | margem teto {r_['margem_teto_proj']:+.1f}%" for _, r_ in dfp.iterrows()], dfp)

with aba10:
    st.subheader("🤖 Motor de Machine Learning — Treinamento ao Vivo")
    st.caption("Treina Random Forest com dados reais do Yahoo Finance. Re-treina automaticamente a cada 4h.")
    
    if not HAS_ML:
        st.warning("⚠️ Módulo `motor_ml` não encontrado. Verifique se o arquivo `motor_ml.py` existe.")
    else:
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            tk_ml = st.text_input("Ticker ML", value=ticker_input if ticker_input else "NVO").upper()
        with col2:
            horizon = st.selectbox("Horizonte", [1, 2, 4, 8, 24], index=2, format_func=lambda x: f"{x}h")
        with col3:
            auto_train = st.checkbox("Auto-retrain", value=True)
        
        if st.button("🚀 Treinar/Atualizar Modelo", type="primary"):
            with st.spinner(f"Treinando modelo para {tk_ml}..."):
                ml = ClassificadorDeMercado(tk_ml, horizonte_dias=horizon)
                ok, meta = ml.treinar(forcar_retreino=True)
                if ok:
                    st.success(f"✅ Treinado! Acurácia: {meta['acuracia']:.1%} | Amostras: {meta['amostras']}")
                    st.session_state[f'ml_{tk_ml}'] = ml
                else:
                    st.error(f"❌ {meta}")
        
        if st.button("🔮 Prever Agora"):
            ml = st.session_state.get(f'ml_{tk_ml}')
            if not ml:
                ml = ClassificadorDeMercado(tk_ml, horizonte_dias=horizon)
            
            if auto_train:
                ml.retrain_if_needed(max_age_hours=4)
            
            with st.spinner("Calculando predição..."):
                pred = ml.prever()
                regime = ml.detectar_regime()
            
            if pred and "erro" not in pred:
                st.markdown("---")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Direção Prevista", pred['sinal'].split()[0])
                m2.metric("P(Alta)", f"{pred['probabilidade_alta']:.1%}")
                m3.metric("P(Baixa)", f"{pred['probabilidade_baixa']:.1%}")
                m4.metric("Confiança", f"{pred['confianca']:.1%}")
                
                signal_color = {"COMPRA": "🟢", "VENDA": "🔴", "NEUTRO": "⚪"}
                st.markdown(f"### SINAL: {signal_color.get(pred['sinal'].split()[0], '')} **{pred['sinal']}**")
                
                st.markdown("**Regime de Mercado Atual:**")
                st.markdown(f"- Regime: **{regime['regime']}**")
                st.markdown(f"- Retorno 20d: **{regime['retorno_20d']:+.2f}%**")
                st.markdown(f"- Preço atual: **{regime['preco_atual']:.2f}**")
                st.markdown(f"- SMA50: **{regime['sma_50']:.2f}** | SMA200: **{regime['sma_200']:.2f}**")
            else:
                st.error(pred.get('erro', 'Erro desconhecido'))
