"""Painel do analista (Streamlit).

Arranque:  streamlit run app/painel.py        (com a API a correr; endereço em config.toml ou PFC_API_URL)
Páginas: Alertas | Detalhe do alerta | Explicações globais | Decisões do analista
"""
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.motor import APP_DIR, fmt_num, load_config  # noqa: E402
from app.nomes_atributos import nome_pt  # noqa: E402

PAGINAS = ["Alertas", "Detalhe do alerta", "Explicações globais", "Decisões do analista"]
FAMILIAS = ["Reconhecimento", "Negação de serviço", "Força bruta", "Outros ataques"]
API = load_config()["painel"]["api_url"]

st.set_page_config(page_title="Detecção explicável de intrusões", page_icon="🛡️", layout="wide")


# --------------------------------------------------------------------------- acesso à API
def api_get(path: str, **params):
    r = requests.get(f"{API}{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def api_post(path: str, body: dict):
    r = requests.post(f"{API}{path}", json=body, timeout=30)
    r.raise_for_status()
    return r.json()


def ir_para(pagina: str, **params):
    st.query_params.clear()
    st.query_params["pagina"] = pagina
    for k, v in params.items():
        st.query_params[k] = str(v)
    st.rerun()


def hora_local(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def tabela_alertas(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "ID": r["id"], "Recebido em": hora_local(r["recebido_em"]), "Fluxo": r.get("id_fluxo") or "—",
        "Origem": r.get("ip_origem") or "—", "Destino": r.get("ip_destino") or "—",
        "Porto destino": r.get("porto_destino") or "—",
        "Probabilidade": r["probabilidade"], "Família provável": r["familia"],
        "Atributo principal": r["top_atributos"][0]["nome_pt"] if r["top_atributos"] else "—",
        "Decisão": r.get("decisao") or "por decidir",
    } for r in rows])


# --------------------------------------------------------------------------- páginas
def pagina_alertas():
    st.header("Alertas")
    with st.sidebar:
        st.subheader("Filtros")
        hoje = date.today()
        periodo = st.date_input("Período", value=(hoje - timedelta(days=7), hoje), format="DD/MM/YYYY")
        familias = st.multiselect("Família provável", FAMILIAS, default=FAMILIAS)
        prob_min = st.slider("Confiança mínima (probabilidade)", 0.0, 1.0, 0.0, 0.01)
        decisao = st.selectbox("Decisão", ["todas", "por decidir", "verdadeiro positivo", "falso positivo"])
    params = {"prob_min": prob_min}
    if isinstance(periodo, tuple) and len(periodo) == 2:
        params["desde"] = datetime.combine(periodo[0], time.min).astimezone(timezone.utc).isoformat()
        params["ate"] = datetime.combine(periodo[1], time.max).astimezone(timezone.utc).isoformat()
    if familias:
        params["familia"] = familias
    if decisao != "todas":
        params["decisao"] = decisao
    rows = api_get("/alertas", **params) if familias else []
    df = tabela_alertas(rows)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alertas", len(df))
    c2.metric("Por decidir", int((df["Decisão"] == "por decidir").sum()) if len(df) else 0)
    c3.metric("Verdadeiros positivos", int((df["Decisão"] == "verdadeiro positivo").sum()) if len(df) else 0)
    c4.metric("Falsos positivos", int((df["Decisão"] == "falso positivo").sum()) if len(df) else 0)
    if not len(df):
        st.info("Nenhum alerta com os filtros escolhidos.")
        return
    st.dataframe(df, hide_index=True, use_container_width=True, height=460,
                 column_config={"Probabilidade": st.column_config.ProgressColumn(
                     "Probabilidade", format="%.3f", min_value=0.0, max_value=1.0)})
    c1, c2, _ = st.columns([1, 1, 3])
    alvo = c1.selectbox("Abrir alerta n.º", df["ID"].tolist(), label_visibility="collapsed")
    if c2.button("Ver detalhe", type="primary"):
        ir_para("Detalhe do alerta", id=alvo)
    st.download_button("Exportar CSV", df.to_csv(index=False).encode("utf-8"), "alertas.csv", "text/csv")


def traduzir_eixos(fig) -> None:
    """Traduz o rótulo agregado do SHAP ("N other features" / "Sum of N other features")."""
    for ax in fig.axes:
        labels = [t.get_text() for t in ax.get_yticklabels()]
        if any("other features" in l for l in labels):
            ax.set_yticks(ax.get_yticks())
            ax.set_yticklabels([l.replace("Sum of ", "Soma de ").replace("other features", "outros atributos")
                                for l in labels])


def waterfall(a: dict):
    feats = list(a["shap"])
    ex = shap.Explanation(values=np.array([a["shap"][f] for f in feats]), base_values=a["valor_base"],
                          data=np.array([a["valores"][f] for f in feats]),
                          feature_names=[nome_pt(f) for f in feats])
    plt.figure()
    shap.plots.waterfall(ex, max_display=10, show=False)
    fig = plt.gcf()
    traduzir_eixos(fig)
    fig.set_size_inches(9, 5.5)
    return fig


def pagina_detalhe():
    alerta_id = st.query_params.get("id")
    if alerta_id is None:
        st.info("Escolha um alerta na página **Alertas**.")
        return
    try:
        a = api_get(f"/alertas/{alerta_id}")
    except requests.HTTPError:
        st.error(f"Alerta {alerta_id} não encontrado.")
        return
    st.header(f"Alerta n.º {a['id']}")
    c1, c2, c3, c4 = st.columns([1, 1.6, 1, 1])
    c1.metric("Probabilidade de ataque", f"{a['probabilidade']:.3f}".replace(".", ","))
    c2.metric("Família provável", a["familia"], f"{a['prob_familia']:.0%} de confiança", delta_color="off")
    c3.metric("Limiar do modelo", f"{a['limiar']:.3f}".replace(".", ","))
    c4.metric("Decisão", a.get("decisao") or "por decidir")
    st.caption(f"Recebido em {hora_local(a['recebido_em'])} · variante do modelo: {a['variante']} · fluxo "
               f"{a.get('id_fluxo') or '—'} · {a.get('ip_origem') or '—'} → {a.get('ip_destino') or '—'}:"
               f"{a.get('porto_destino') or '—'}")
    st.info(a["explicacao"], icon="💡")

    esq, dir_ = st.columns([1.15, 1])
    with esq:
        st.subheader("Contribuição de cada atributo (SHAP)")
        st.pyplot(waterfall(a), clear_figure=True)
        st.caption("Vermelho: aumenta a probabilidade de ataque; azul: reduz. Valores em log-odds; "
                   "E[f(X)] é o valor médio do modelo e f(x) o valor para este fluxo.")
    with dir_:
        st.subheader("5 atributos principais")
        st.dataframe(pd.DataFrame([{"Atributo": t["nome_pt"], "Nome técnico": t["atributo"],
                                    "Valor": fmt_num(t["valor"]), "Contribuição": round(t["contribuicao"], 3)}
                                   for t in a["top_atributos"]]), hide_index=True, use_container_width=True)
        st.subheader("Decisão do analista")
        analista = st.text_input("Analista", value=st.session_state.get("analista", ""), placeholder="nome ou iniciais")
        nota = st.text_area("Nota (opcional)", value=a.get("nota") or "", height=80)
        b1, b2 = st.columns(2)
        for col, dec, tipo in ((b1, "verdadeiro positivo", "primary"), (b2, "falso positivo", "secondary")):
            if col.button(f"Marcar como {dec}", type=tipo, use_container_width=True):
                st.session_state["analista"] = analista
                api_post(f"/alertas/{a['id']}/decisao", {"decisao": dec, "analista": analista or None, "nota": nota or None})
                st.session_state["mensagem"] = f"Alerta n.º {a['id']} registado como **{dec}**."
                st.rerun()
        if st.session_state.get("mensagem"):
            st.success(st.session_state.pop("mensagem"))
        if a.get("decidido_em"):
            st.caption(f"Última decisão: {a['decisao']} por {a.get('analista') or '—'} em {hora_local(a['decidido_em'])}")
    if st.button("← Voltar aos alertas"):
        ir_para("Alertas")


def pagina_global():
    info = api_get("/modelo")
    st.header("Explicações globais")
    st.caption(f"{info['descricao']} · limiar {info['limiar']:.3f} · F1 macro na validação combinada "
               f"{info['f1_macro_validacao']:.4f}")
    imp = pd.DataFrame(api_get("/explicacao-global"))
    esq, dir_ = st.columns([2, 3])
    with esq:
        st.subheader("Importância média dos atributos")
        top = imp.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.barh(top["nome_pt"], top["shap_medio_abs"], color="#4C72B0")
        ax.set_xlabel("|SHAP| médio (log-odds)")
        ax.tick_params(axis="y", labelsize=9)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
    with dir_:
        st.subheader("Distribuição das contribuições")
        png = APP_DIR / f"global_{info['variante']}.png"
        if png.exists():
            st.image(str(png), use_container_width=True)
        st.caption("Cada ponto é um fluxo de teste (metade benignos, metade ataques). À direita do zero, o atributo "
                   "aumenta a probabilidade de ataque; a cor indica se o valor do atributo é alto ou baixo.")
    with st.expander("Tabela completa"):
        st.dataframe(imp.rename(columns={"atributo": "Nome técnico", "nome_pt": "Atributo",
                                         "shap_medio_abs": "|SHAP| médio"}), hide_index=True, use_container_width=True)


def pagina_decisoes():
    st.header("Decisões do analista")
    rows = [r for r in api_get("/alertas") if r.get("decisao")]
    total = len(api_get("/alertas"))
    if not rows:
        st.info("Ainda não há decisões registadas.")
        return
    df = pd.DataFrame([{"ID": r["id"], "Decidido em": hora_local(r["decidido_em"]), "Analista": r.get("analista") or "—",
                        "Decisão": r["decisao"], "Família provável": r["familia"], "Probabilidade": r["probabilidade"],
                        "Atributo principal": r["top_atributos"][0]["nome_pt"], "Nota": r.get("nota") or ""}
                       for r in rows]).sort_values("Decidido em", ascending=False)
    vp, fp = int((df["Decisão"] == "verdadeiro positivo").sum()), int((df["Decisão"] == "falso positivo").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alertas revistos", f"{len(df)} de {total}")
    c2.metric("Verdadeiros positivos", vp)
    c3.metric("Falsos positivos", fp)
    c4.metric("Precisão observada", f"{vp / len(df):.0%}")
    st.dataframe(df, hide_index=True, use_container_width=True,
                 column_config={"Probabilidade": st.column_config.NumberColumn(format="%.3f")})
    por_fam = df.groupby(["Família provável", "Decisão"]).size().unstack(fill_value=0)
    st.subheader("Decisões por família provável")
    por_fam = por_fam.reindex(columns=["verdadeiro positivo", "falso positivo"], fill_value=0)
    st.bar_chart(por_fam, horizontal=True, height=260, color=["#2E8B57", "#C44E52"])
    st.download_button("Exportar decisões (CSV)", df.to_csv(index=False).encode("utf-8"), "decisoes.csv", "text/csv")


# --------------------------------------------------------------------------- navegação
pagina_url = st.query_params.get("pagina", "Alertas")
with st.sidebar:
    st.title("🛡️ NIDS explicável")
    pagina = st.radio("Página", PAGINAS, index=PAGINAS.index(pagina_url) if pagina_url in PAGINAS else 0)
    if pagina != pagina_url:
        ir_para(pagina, **({"id": st.query_params["id"]} if "id" in st.query_params and pagina == "Detalhe do alerta" else {}))
try:
    {"Alertas": pagina_alertas, "Detalhe do alerta": pagina_detalhe,
     "Explicações globais": pagina_global, "Decisões do analista": pagina_decisoes}[pagina]()
except requests.ConnectionError:
    st.error(f"Não foi possível contactar a API em {API}. Arranque-a com: uvicorn app.api:app --port 8000")
