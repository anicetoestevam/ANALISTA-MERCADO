import numpy as np
import streamlit as st

st.set_page_config(page_title="Teste BSM", page_icon="🧪")
st.title("🧪 Teste da biblioteca bsm")

try:
    from bsm import (Contract, Market, OptionKind, greeks, call_price, put_price,
                     implied_volatility, jump_price, JumpParameters, volatility_smile,
                     parity_residual, price_bounds)
except Exception as e:
    st.error(f"❌ Falha ao importar a pasta bsm: {type(e).__name__}: {e}")
    st.info("Confirme que existe a pasta bsm/ na raiz do repositório com o __init__.py.")
    st.stop()

st.success("✅ Pasta bsm importada com sucesso")

S, K, T, r, q, v = 100.0, 105.0, 0.5, 0.05, 0.02, 0.25
resultados = []
def checa(nome, cond, detalhe=""):
    resultados.append((nome, bool(cond), detalhe))

try:
    c = call_price(100, 100, 0.05, 0.0, 1.0, 0.20)
    checa("Black-Scholes (referência 10.4506)", abs(c - 10.4506) < 1e-3, f"{c:.4f}")
    cp, pp = call_price(S, K, r, q, T, v), put_price(S, K, r, q, T, v)
    res = parity_residual(cp, pp, S, K, r, q, T)
    checa("Paridade put-call", abs(res) < 1e-10, f"resíduo {res:.2e}")
    lo, hi = price_bounds(OptionKind.CALL, S, K, r, q, T)
    checa("Limites de não-arbitragem", lo <= cp <= hi, f"{lo:.3f} ≤ {cp:.3f} ≤ {hi:.3f}")
    g = greeks(Contract(K, T, OptionKind.CALL), Market(S, r, v, q))
    h = 1e-3
    d_num = (call_price(S+h, K, r, q, T, v) - call_price(S-h, K, r, q, T, v)) / (2*h)
    checa("Delta vs diferença finita", abs(g.delta - d_num) < 1e-6, f"{g.delta:.5f}")
    iv = implied_volatility(cp, OptionKind.CALL, S, K, r, q, T)
    checa("Volatilidade implícita (ida e volta)", abs(iv - v) < 1e-8, f"{iv:.6f}")
    sem = jump_price(OptionKind.CALL, S, K, r, q, T, v, JumpParameters(0.0, 0.0, 0.0))
    checa("Merton sem saltos = BS", abs(sem - cp) < 1e-10, f"{sem:.6f}")
    strikes = np.array([85.0, 100.0, 115.0])
    smile = volatility_smile(strikes, spot=S, rate=r, dividend_yield=q, maturity=T,
                             volatility=0.2, jumps=JumpParameters(0.5, -0.1, 0.15))
    checa("Smile de volatilidade", np.all(np.isfinite(smile)) and smile.std() > 0,
          str(np.round(smile, 4)))
except Exception as e:
    st.error(f"❌ Erro durante os testes: {type(e).__name__}: {e}")
    st.stop()

for nome, ok, det in resultados:
    st.write(("✅" if ok else "❌") + f" **{nome}** — {det}")

if all(ok for _, ok, _ in resultados):
    st.balloons()
    st.success("Todos os testes passaram. A bsm funciona e o deploy está OK.")
else:
    st.error("Alguns testes falharam.")
