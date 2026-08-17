import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import math, logging, warnings, io, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from datetime import datetime
from data_sources import buscar_dados_inteligente, buscar_info_ativo

# Importações da biblioteca BSM
try:
    from bsm.types import Contract, Market, OptionKind
    from bsm.pricing import price as bsm_price, d1_d2
    from bsm.greeks import greeks as bsm_greeks
    from bsm.implied import implied_volatility, ImpliedVolatilityError
    from bsm.merton import JumpParameters, jump_price, volatility_smile
    from bsm.bounds import price_bounds
    HAS_BSM = True
except ImportError:
    HAS_BSM = False
    st.warning("⚠️ Biblioteca BSM não encontrada. Algumas funcionalidades de opções estarão limitadas.")

# Importações do Motor ML
try:
    from motor_ml import ClassificadorDeMercado
    HAS_ML = True
except ImportError:
    HAS_ML = False

st.set_page_config(page_title="Analisador Financeiro Integrado", layout="wide", page_icon="📊")
logging.getLogger('yfinance').setLevel(logging.CRITICAL)
logging.getLogger('peewee').setLevel(logging.CRITICAL)
warnings.filterwarnings('ignore')

# ==============================================================================
# CONSTANTES
# ==============================================================================
DY_BAZIN_BR=0.06; DY_BAZIN_US=0.05
DY_MIN_BR=0.06; DY_MIN_US=0.04; GRAHAM_FACTOR=22.5; JANELA_DPA_MEDIO_PAINEL=4
APLICAR_IR_JCP=True; PCT_JCP_ESTIMADO=0.13; ROE_MIN_SUSTENTAVEL=12.0
ROE_MIN_PREMIUM=12.0; PAYOUT_MAX_PREMIUM=70.0
PAYOUT_MAX_BR=100.0; PAYOUT_MAX_US=75.0; RISCO_PCT_PADRAO=0.01
DY_MAX_SANIDADE=25.0; CHOWDER_DEFENSIVE=12.0; CAGR_MAXIMO=25.0
IR_RETIDO_EUA=0.30; IR_JCP_BR=0.15; REINVESTIMENTO_DRIP=True

MESES_ANO=["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]
CICLOS_EUA={"M":MESES_ANO,"T1":["Jan","Abr","Jul","Out"],"T2":["Fev","Mai","Ago","Nov"],"T3":["Mar","Jun","Set","Dez"]}
FREQ_BR_DIVISOR={"M":12,"B":6,"T":4,"S":2,"A":1}
FREQ_EUA_DIVISOR={"M":12,"T1":4,"T2":4,"T3":4}
ESPECIFICACOES_FUTUROS={"ES=F":{"multiplier":50,"margin":12320},"MES=F":{"multiplier":5,"margin":1232},
"NQ=F":{"multiplier":20,"margin":17600},"MNQ=F":{"multiplier":2,"margin":1760},
"CL=F":{"multiplier":1000,"margin":6600},"GC=F":{"multiplier":100,"margin":11000}}

# ==============================================================================
# BASE DE DADOS COMPLETA (copie do seu código original)
# ==============================================================================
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

# ==============================================================================
# FUNÇÕES AUXILIARES (copie TODAS do seu código original)
# ==============================================================================

def expandir_meses_brasil(mes_ancora, frequencia):
    if not mes_ancora or mes_ancora not in MESES_ANO: return []
    idx=MESES_ANO.index(mes_ancora)
    if frequencia=="M": return MESES_ANO[:]
    elif frequencia=="B": return [MESES_ANO[(idx+i*2)%12] for i in range(6)]
    elif frequencia=="T": return [MESES_ANO[(idx+i*3)%12] for i in range(4)]
    elif frequencia=="S": return [MESES_ANO[(idx+i*6)%12] for i in range(2)]
    else: return [mes_ancora]

def _parse_base(raw_str, mercado):
    lista=[]
    for linha in raw_str.strip().splitlines():
        linha=linha.strip()
        if not linha or linha.startswith("#"): continue
        campos=(linha.split(";")+[""]*9)[:9]
        t,nome,p,teto,dpa,dy,campo7,campo8,categoria=campos
        if mercado=="BR":
            mes_ancora,frequencia=campo7,campo8 or "A"
            meses_pagamento=expandir_meses_brasil(mes_ancora,frequencia)
            divisor=FREQ_BR_DIVISOR.get(frequencia,1)
            freq_label={"M":"MENSAL","B":"BIMESTRAL","T":"TRIMESTRAL","S":"SEMESTRAL","A":"ANUAL"}.get(frequencia,"ANUAL")
        else:
            ciclo=campo7
            meses_pagamento=CICLOS_EUA.get(ciclo,[])
            divisor=FREQ_EUA_DIVISOR.get(ciclo,4)
            freq_label="MENSAL" if ciclo=="M" else ciclo
            frequencia=ciclo
        lista.append({"ticker":t,"empresa":nome,"mercado":mercado,
            "categoria":categoria or ("B3" if mercado=="BR" else "US"),
            "preco":float(p) if p else 0.0,"preco_teto":float(teto) if teto else 0.0,
            "dpa_projetivo":float(dpa) if dpa else 0.0,"dy_projetivo":float(dy) if dy else 0.0,
            "mdi":campo7,"frequencia":frequencia,"meses_pagamento":meses_pagamento,
            "divisor":divisor,"freq_label":freq_label})
    return lista

EMPRESAS_LISTA_TODAS=_parse_base(_BASE_RAW_BR,"BR")+_parse_base(_BASE_RAW_US,"US")
EMPRESAS_DICT={e["ticker"]:e for e in EMPRESAS_LISTA_TODAS}

def calendario_mdi(mercado_filtro=None):
    cal={m:[] for m in MESES_ANO}
    for e in EMPRESAS_LISTA_TODAS:
        if mercado_filtro and e["mercado"]!=mercado_filtro: continue
        if e["preco"]<=0 or e["dy_projetivo"]<=0: continue
        for mes in e.get("meses_pagamento",[]):
            if mes in cal:
                c=dict(e); c["mes_referencia"]=mes; cal[mes].append(c)
    for mes in cal: cal[mes].sort(key=lambda x:x["dy_projetivo"],reverse=True)
    return cal

def sigla_busca_yfinance(t, mercado="BR"):
    if t.endswith("=F") or "." in t: return t
    if mercado=="BR" and any(c.isdigit() for c in t): return t+".SA"
    return t

def _fmt_payout(v):
    if v is None or (isinstance(v,float) and pd.isna(v)): return "N/D"
    flag=" 🚨" if v>100 else (" ⚠️" if v>90 else "")
    return f"{v:.1f}%{flag}"

def _finalizar_figura(fig,titulo,altura=460):
    fig.update_layout(title=dict(text=f"<b>{titulo}</b>",x=0.5,xanchor='center',font=dict(size=16)),
        height=altura,template='plotly_white',hovermode='x unified',
        legend=dict(orientation='h',yanchor='top',y=-0.15,x=0,font=dict(size=10)),
        margin=dict(l=60,r=30,t=50,b=90))
    return fig

# ==============================================================================
# FUNÇÕES DE GRÁFICOS (copie TODAS do seu código original)
# ==============================================================================

def graf_preco_tetos(a):
    m,hist=a['moeda'],a['hist_1y']
    if hist.empty: return None
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=hist.index,y=hist['Close'],mode='lines',name='Preço Fechamento',line=dict(color='royalblue',width=2)))
    if a['min_52w']>0: fig.add_hrect(y0=a['min_52w'],y1=a['preco']*0.95,fillcolor="red",opacity=0.05,line_width=0,annotation_text="Zona Bear (Suporte)",annotation_position="bottom right")
    if a['max_52w']>0: fig.add_hrect(y0=a['preco']*1.05,y1=a['max_52w'],fillcolor="green",opacity=0.05,line_width=0,annotation_text="Zona Bull (Alvo)",annotation_position="top right")
    for nome,val,cor,dash in [("Teto Bazin Médio",a['tetos']['medio_4y'],'green','dash'),("Teto Bazin Projetivo",a['tetos']['proj_liq'],'mediumseagreen','dashdot'),("Valor Graham",a['v_graham'],'orange','dot')]:
        if val and val>0:
            fig.add_trace(go.Scatter(x=[hist.index[0],hist.index[-1]],y=[val,val],mode='lines',name=f"{nome} ({m}{val:.2f})",line=dict(color=cor,width=2,dash=dash)))
    if 'niveis_compra' in a:
        for nome,val,cor in [("Nível 1 Agressivo",a['niveis_compra']['n1'],'yellow'),("Nível 2 Moderado",a['niveis_compra']['n2'],'orange'),("Nível 3 Conservador",a['niveis_compra']['n3'],'red')]:
            if val>0: fig.add_trace(go.Scatter(x=[hist.index[0],hist.index[-1]],y=[val,val],mode='lines',name=f"{nome} ({m}{val:.2f})",line=dict(color=cor,width=1.5,dash='dot')))
    fig.update_yaxes(title_text=f"Preço ({m})")
    return _finalizar_figura(fig,f"{a['ticker']} — Preço × Tetos × Zonas de Assimetria")

# ... (COPIE TODAS AS OUTRAS FUNÇÕES DE GRÁFICO DO SEU CÓDIGO ORIGINAL AQUI)

# ==============================================================================
# INTERFACE STREAMLIT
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

aba1, aba2, aba3, aba4, aba5, aba6 = st.tabs([
    " Rankings & Garimpo", 
    " Raio-X Individual", 
    " Motor de Opções (BSM)", 
    "🤖 Motor de ML", 
    "💼 Minha Carteira", 
    "📅 Calendário MDI"
])

# ABA 1: Rankings & Garimpo
with aba1:
    st.subheader("Top 5 Melhores Tetos de Preço (Margem de Segurança)")
    candidatos = [dict(e, margem_teto=(e['preco_teto'] - e['preco']) / e['preco'] * 100) 
                  for e in EMPRESAS_LISTA_TODAS if (not mf or e['mercado'] == mf) and e['preco'] > 0]
    top_5 = sorted(candidatos, key=lambda x: x['margem_teto'], reverse=True)[:5]
    
    df_top = pd.DataFrame(top_5)[['ticker', 'empresa', 'preco', 'preco_teto', 'margem_teto', 'dy_projetivo']]
    df_top.rename(columns={'preco': 'Preço Atual', 'preco_teto': 'Teto Bazin', 'margem_teto': 'Margem %', 'dy_projetivo': 'DY Proj %'}, inplace=True)
    st.dataframe(df_top.style.format({'Preço Atual': 'R$ {:.2f}', 'Teto Bazin': 'R$ {:.2f}', 'Margem %': '{:.1f}%', 'DY Proj %': '{:.2f}%'}), width='stretch', hide_index=True)

# ABA 2: Raio-X Individual
with aba2:
    if btn_analisar and ticker_input:
        sigla = sigla_busca_yfinance(ticker_input, "BR" if any(c.isdigit() for c in ticker_input) else "US")
        with st.spinner(f"Processando dados fundamentalistas de {sigla}..."):
            try:
                # ✅ Busca usando o módulo data_sources (com cache)
                hist_1y = buscar_dados_inteligente(sigla, periodo="1y", intervalo="1d")
                info = buscar_info_ativo(sigla)
                
                # ✅ Validação: se não conseguiu buscar dados, para aqui
                if hist_1y is None or hist_1y.empty:
                    st.error(f"Não foi possível obter dados de {sigla}. Tente novamente mais tarde.")
                    st.stop()
                
                preco_atual = float(hist_1y['Close'].iloc[-1]) if not hist_1y.empty else 0.0
                eps = float(info.get("trailingEps", 0) or 0)
                bvps = float(info.get("bookValue", 0) or 0)
                roe = float(info.get("returnOnEquity", 0) or 0) * 100
                
                dpa_estimado = float(info.get("dividendRate", 0) or 0)
                teto_bazin = dpa_estimado / DY_BAZIN_BR if sigla.endswith(".SA") else dpa_estimado / DY_BAZIN_US
                valor_graham = math.sqrt(GRAHAM_FACTOR * eps * bvps) if eps > 0 and bvps > 0 else 0.0
                
                dados_ativo = {
                    "ticker": ticker_input,
                    "moeda": "R$" if sigla.endswith(".SA") else "$",
                    "preco": preco_atual,
                    "hist_1y": hist_1y,
                    "roe": roe,
                    "tetos": {"medio_4y": teto_bazin},
                    "v_graham": valor_graham
                }
                
                st.subheader(f"{dados_ativo['ticker']} — {dados_ativo['moeda']}{dados_ativo['preco']:.2f}")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("ROE", f"{roe:.1f}%")
                col2.metric("Teto Bazin", f"{dados_ativo['moeda']}{teto_bazin:.2f}")
                col3.metric("Valor Graham", f"{dados_ativo['moeda']}{valor_graham:.2f}" if valor_graham > 0 else "N/A")
                
                fig = graf_preco_tetos(dados_ativo)
                if fig:
                    st.plotly_chart(fig, width='stretch')
                
            except Exception as e:
                st.error(f"Erro ao buscar dados: {e}")
    else:
        st.info(" Digite um ticker na barra lateral e clique em 'Analisar Ativo'.")
        
# ABA 3: Motor de Opções (BSM)
with aba3:
    st.subheader("📈 Motor de Opções (Black-Scholes-Merton)")
    
    if not HAS_BSM:
        st.error(" Biblioteca BSM não instalada. Copie a pasta `bsm/` para o diretório do projeto.")
    else:
        col_op1, col_op2 = st.columns([1, 2])
        
        with col_op1:
            st.markdown("#### Parâmetros")
            ticker_op = st.text_input("Ticker da Opção", value="PETR4.SA").upper()
            tipo_op = st.selectbox("Tipo", ["call", "put"])

            hist_op = buscar_dados_inteligente(ticker_op, periodo="5d", intervalo="1d")
            if hist_op is not None and not hist_op.empty:
                preco_spot = float(hist_op['Close'].iloc[-1])
            else:
                preco_spot = 30.0 # Valor padrão se falhar
                st.warning(f"Usando preço padrão para {ticker_op} (falha ao buscar dados).")
            
            preco_exercicio = st.number_input("Strike", value=preco_spot, step=0.5)
            taxa_livre = st.number_input("Taxa Livre de Risco Anual (%)", value=10.5) / 100
            vol_input = st.number_input("Volatilidade Anual (%)", value=30.0) / 100
            dias_ate_venc = st.number_input("Dias até o Vencimento", value=30)
            tempo_anos = dias_ate_venc / 365.0
            
            st.markdown("#### Volatilidade Implícita")
            preco_mercado_op = st.number_input("Preço de Mercado da Opção", value=1.50, step=0.05)
            
            if st.button("Calcular Volatilidade Implícita", type="primary"):
                try:
                    vol_implicita = implied_volatility(
                        preco_mercado_op,
                        OptionKind.CALL if tipo_op == "call" else OptionKind.PUT,
                        preco_spot, preco_exercicio, taxa_livre, 0.0, tempo_anos
                    )
                    st.success(f"Volatilidade Implícita: **{vol_implicita*100:.2f}%**")
                except ImpliedVolatilityError as e:
                    st.error(f"Falha: {e}")

        with col_op2:
            st.markdown("#### Resultados do Pricing (BSM)")
            if st.button("Calcular Preço Teórico e Gregas", type="primary"):
                try:
                    contrato = Contract(strike=preco_exercicio, maturity=tempo_anos, 
                                       kind=OptionKind.CALL if tipo_op == "call" else OptionKind.PUT)
                    mercado = Market(spot=preco_spot, rate=taxa_livre, volatility=vol_input)
                    
                    preco_teorico = bsm_price(contrato, mercado)
                    gregas = bsm_greeks(contrato, mercado)
                    d1, d2 = d1_d2(preco_spot, preco_exercicio, taxa_livre, 0.0, tempo_anos, vol_input)
                    lim_inf, lim_sup = price_bounds(contrato.kind, preco_spot, preco_exercicio, taxa_livre, 0.0, tempo_anos)
                    
                    col_g1, col_g2, col_g3 = st.columns(3)
                    col_g1.metric("Preço Teórico", f"R$ {preco_teorico:.4f}")
                    col_g1.metric("d1 / d2", f"{d1:.3f} / {d2:.3f}")
                    col_g2.metric("Delta", f"{gregas.delta:.4f}")
                    col_g2.metric("Gamma", f"{gregas.gamma:.4f}")
                    col_g3.metric("Vega", f"{gregas.vega/100:.4f}")
                    col_g3.metric("Theta (Dia)", f"{gregas.theta/365:.4f}")
                    
                    st.info(f"Limites de Não-Arbitragem: [R$ {lim_inf:.4f}, R$ {lim_sup:.4f}]")
                except Exception as e:
                    st.error(f"Erro no cálculo: {e}")

# ABA 4: Motor de ML
with aba4:
    st.subheader(" Motor de Machine Learning")
    
    if not HAS_ML:
        st.error("❌ Módulo `motor_ml.py` não encontrado.")
    else:
        col_ml1, col_ml2 = st.columns([1, 2])
        
        with col_ml1:
            ticker_ml = st.text_input("Ticker para ML", value="PETR4.SA").upper()
            horizonte = st.selectbox("Horizonte (dias)", [1, 3, 5, 10], index=2)
            
            if st.button("🚀 Treinar Modelo", type="primary"):
                with st.spinner(f"Treinando modelo para {ticker_ml}..."):
                    classificador = ClassificadorDeMercado(ticker_ml, horizonte_dias=horizonte)
                    sucesso, mensagem = classificador.treinar(forcar_retreino=True)
                    
                    if sucesso:
                        st.success(mensagem)
                        st.session_state[f"ml_model_{ticker_ml}"] = classificador
                    else:
                        st.error(mensagem)

        with col_ml2:
            if st.button("🔮 Gerar Predição"):
                classificador = st.session_state.get(f"ml_model_{ticker_ml}")
                if not classificador:
                    classificador = ClassificadorDeMercado(ticker_ml, horizonte_dias=horizonte)
                    classificador.carregar()
                
                predicao = classificador.prever()
                
                if "erro" in predicao:
                    st.error(predicao["erro"])
                else:
                    col_p1, col_p2, col_p3 = st.columns(3)
                    col_p1.metric("Sinal", predicao["sinal"])
                    col_p2.metric("Prob. Alta", f"{predicao['probabilidade_alta']:.1%}")
                    col_p3.metric("Confiança", f"{predicao['confianca']:.1%}")

# ABA 5: Minha Carteira
with aba5:
    st.subheader("💼 Minha Carteira")
    
    if 'carteira_pos' not in st.session_state:
        st.session_state['carteira_pos'] = []
    
    col1, col2, col3 = st.columns([3, 1, 1])
    novo_tk = col1.text_input("Ticker", placeholder="TAEE4")
    novo_qt = col2.number_input("Quantidade", min_value=1, step=1, value=100)
    
    if col3.button("＋ Adicionar"):
        tk = novo_tk.strip().upper()
        if tk:
            st.session_state['carteira_pos'].append((tk, int(novo_qt)))
            st.rerun()
    
    pos = st.session_state.get('carteira_pos', [])
    
    if pos:
        st.markdown("**Posições:** " + " • ".join(f"{t} ×{q}" for t, q in pos))
        
        if st.button("Calcular Carteira", type="primary"):
            rows = []
            for tk, q in pos:
                try:
                    sigla = sigla_busca_yfinance(tk, "BR" if any(c.isdigit() for c in tk) else "US")
                    hist = buscar_dados_inteligente(sigla, periodo="1y", intervalo="1d")
                    
                    # Validação com indentação correta (dentro do try)
                    if hist is None or hist.empty:
                        continue
                    
                    spot = float(hist['Close'].iloc[-1])
                    rows.append({'Ticker': tk, 'Qtd': q, 'Preço': spot, 'Valor': q * spot})
                except Exception:
                    pass
            
            if rows:
                df_cart = pd.DataFrame(rows)
                st.dataframe(df_cart, width='stretch', hide_index=True)
                st.metric("Valor Total da Carteira", f"R$ {df_cart['Valor'].sum():,.2f}")
    else:
        st.info("Nenhuma posição adicionada ainda.")

# ABA 6: Calendário MDI
with aba6:
    st.subheader("📅 Calendário de Pagamentos (MDI)")
    
    cal = calendario_mdi(mf)
    counts = [len(cal[m]) for m in MESES_ANO]
    
    fig = go.Figure(go.Bar(x=MESES_ANO, y=counts, marker_color='teal', 
                           text=[str(c) for c in counts], textposition='outside'))
    fig.update_layout(height=380, template='plotly_white', 
                     title=dict(text="<b>Pagamentos por Mês</b>", x=0.5))
    st.plotly_chart(fig, width='stretch')
    
    for mes in MESES_ANO:
        with st.expander(f"{mes} — {len(cal[mes])} pagamento(s)"):
            if cal[mes]:
                df_mes = pd.DataFrame(cal[mes])[['ticker', 'empresa', 'preco', 'dy_projetivo', 'freq_label']]
                df_mes.rename(columns={'ticker': 'Ticker', 'empresa': 'Empresa', 'preco': 'Preço', 
                                      'dy_projetivo': 'DY %', 'freq_label': 'Freq'}, inplace=True)
                st.dataframe(df_mes, width='stretch', hide_index=True)
