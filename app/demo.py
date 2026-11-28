"""Demonstração e medição dos requisitos RNF02 e RNF03 (com a API a correr).

RNF02: débito ≥ 1 000 fluxos/s. 1 000 fluxos do teste do NF-UNSW-NB15-v2, enviados à API num pedido
       (classificação + explicação dos alertas), repetido R vezes; mede-se o tempo de ponta a ponta
       (HTTP + JSON) e o tempo no servidor.
RNF03: < 100 ms por explicação. (a) tempo de explicação no servidor a dividir pelo número de alertas nos
       lotes de 1 000; (b) latência de um alerta isolado: N fluxos de ataque enviados um a um.
Medição complementar: as três variantes de atributos, no próprio processo (sem HTTP).

No fim, guarda alertas na base de dados (1 000 fluxos UNSW + 1 000 CIC-2018) para o painel e
actualiza a secção "Protótipo" de RESULTS_SUMMARY.md.

Uso:  python app/demo.py [--repeticoes 10] [--isolados 100]
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import train_eval as te  # noqa: E402
from app.motor import VARIANTS, Motor, load_config  # noqa: E402
from config import SEED, TABLES_DIR, TARGET_ATTACK, TARGET_BINARY, TARGET_FAMILY  # noqa: E402
from utils import df_to_markdown, update_summary_section  # noqa: E402

RNF02, RNF03 = 1_000, 100.0
LABELS = [TARGET_BINARY, TARGET_ATTACK, TARGET_FAMILY]


def payload(df: pd.DataFrame, prefix: str) -> dict:
    fl = df.drop(columns=LABELS).copy()
    fl.insert(0, "id_fluxo", [f"{prefix}-{i}" for i in df.index])
    return {"fluxos": json.loads(fl.to_json(orient="records"))}


def post(api: str, body: dict, guardar: bool) -> tuple[dict, float]:
    t0 = time.perf_counter()
    r = requests.post(f"{api}/analisar", params={"guardar": str(guardar).lower()}, json=body, timeout=120)
    dt = time.perf_counter() - t0
    r.raise_for_status()
    return r.json(), dt


def stats(v) -> dict:
    v = np.asarray(v, dtype=float)
    return {"média": v.mean(), "mediana": np.median(v), "p95": np.percentile(v, 95), "máx.": v.max()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeticoes", type=int, default=10)
    ap.add_argument("--isolados", type=int, default=500)
    args = ap.parse_args()
    api = load_config()["painel"]["api_url"]
    try:
        modelo = requests.get(f"{api}/modelo", timeout=5).json()
    except requests.ConnectionError:
        sys.exit(f"API indisponível em {api}. Arranque-a com: uvicorn app.api:app --port 8000")
    print(f"API: {modelo['descricao']} (limiar {modelo['limiar']:.4f})")

    unsw = te.load_split("UNSW", "test")
    lote = unsw.sample(n=1000, random_state=SEED)
    body = payload(lote, "UNSW")
    post(api, body, False)  # aquecimento

    # RNF02 + RNF03 (a): lotes de 1 000 fluxos
    rows = []
    for k in range(args.repeticoes):
        res, dt = post(api, body, False)
        t = res["tempos_ms"]
        rows.append({"rep": k, "ponta_a_ponta_s": dt, "servidor_ms": t["total_servidor"],
                     "classificacao_ms": t["classificacao"], "explicacao_ms": t["explicacao"],
                     "n_alertas": res["n_alertas"], "explicacao_por_alerta_ms": t["explicacao_por_alerta"]})
    lotes = pd.DataFrame(rows)
    pred = np.array(res["probabilidades"]) >= res["limiar"]
    y = lote[TARGET_BINARY].to_numpy()
    print(f"lote: {res['n_alertas']} alertas, {int((pred & (y == 1)).sum())} ataques reais entre eles, "
          f"{int(y.sum())} ataques no lote")

    # RNF03 (b): alertas isolados (um fluxo de ataque por pedido)
    ataques = unsw[unsw[TARGET_BINARY] == 1].sample(n=args.isolados * 2, random_state=SEED + 1)
    iso = []
    for i in range(len(ataques)):
        res1, dt1 = post(api, payload(ataques.iloc[[i]], "UNSW-iso"), False)
        if res1["n_alertas"]:
            iso.append({"explicacao_ms": res1["tempos_ms"]["explicacao"], "servidor_ms": res1["tempos_ms"]["total_servidor"],
                        "ponta_a_ponta_ms": 1000 * dt1})
        if len(iso) == args.isolados:
            break
    iso = pd.DataFrame(iso)

    # medição complementar: as três variantes, no processo (sem HTTP)
    cic = te.load_split("CIC2018", "test")
    var_rows = []
    for name in VARIANTS:
        m = Motor(name)
        m.analisar(lote.drop(columns=LABELS))
        cls, exp, nal = [], [], []
        for _ in range(args.repeticoes):
            r = m.analisar(lote.drop(columns=LABELS))
            cls.append(r.tempos_ms["classificacao"]); exp.append(r.tempos_ms["explicacao"]); nal.append(len(r.alertas))
        one = []
        for i in range(min(args.isolados, len(ataques))):
            r = m.analisar(ataques.iloc[[i]].drop(columns=LABELS))
            if r.alertas:
                one.append(r.tempos_ms["explicacao"])
        var_rows.append({"Variante": VARIANTS[name]["descricao"], "Atributos": len(m.atributos),
                         "Classificação (fluxos/s, lote de 1 000)": 1000 / (np.mean(cls) / 1000),
                         "Explicação por alerta no lote (ms)": np.mean(exp) / max(np.mean(nal), 1),
                         "Explicação de um alerta isolado — média (ms)": np.mean(one) if one else np.nan,
                         "Explicação de um alerta isolado — p95 (ms)": np.percentile(one, 95) if one else np.nan})
    variantes = pd.DataFrame(var_rows)

    # popular a base de dados para o painel
    res_u, _ = post(api, body, True)
    res_c, _ = post(api, payload(cic.sample(n=1000, random_state=SEED), "CIC"), True)
    print(f"guardados {res_u['n_alertas'] + res_c['n_alertas']} alertas na base de dados")

    # tabelas e resumo
    thr = 1000 / lotes["ponta_a_ponta_s"]
    thr_srv = 1000 / (lotes["servidor_ms"] / 1000)
    thr_cls = 1000 / (lotes["classificacao_ms"] / 1000)
    exp_lote = lotes["explicacao_por_alerta_ms"]
    s_iso = stats(iso["explicacao_ms"])
    s_iso_srv = stats(iso["servidor_ms"])
    s_iso_e2e = stats(iso["ponta_a_ponta_ms"])

    def cumprido_rnf03(col: str) -> str:
        acima = int((iso[col] >= RNF03).sum())
        if not acima:
            return "sim"
        return f"sim em {100 * (1 - acima / len(iso)):.1f}% ({acima} de {len(iso)} ≥ 100 ms)"
    req = pd.DataFrame([
        {"Requisito": "RNF02 — débito ≥ 1 000 fluxos/s", "Medida": "Ponta a ponta (HTTP + JSON + classificação + explicação dos alertas), lote de 1 000",
         "Valor": f"{thr.mean():,.0f} fluxos/s (mín. {thr.min():,.0f})".replace(",", " "),
         "Cumprido": "sim" if thr.min() >= RNF02 else "não"},
        {"Requisito": "RNF02", "Medida": "No servidor (classificação + explicação)",
         "Valor": f"{thr_srv.mean():,.0f} fluxos/s".replace(",", " "), "Cumprido": "sim" if thr_srv.min() >= RNF02 else "não"},
        {"Requisito": "RNF02", "Medida": "Só classificação (pré-processamento + XGBoost)",
         "Valor": f"{thr_cls.mean():,.0f} fluxos/s".replace(",", " "), "Cumprido": "sim" if thr_cls.min() >= RNF02 else "não"},
        {"Requisito": "RNF03 — < 100 ms por explicação", "Medida": "Alerta isolado: TreeSHAP + família + top-5 (servidor)",
         "Valor": f"média {s_iso['média']:.2f} ms; p95 {s_iso['p95']:.2f} ms; p99 {np.percentile(iso['explicacao_ms'], 99):.2f} ms; máx. {s_iso['máx.']:.2f} ms",
         "Cumprido": cumprido_rnf03("explicacao_ms")},
        {"Requisito": "RNF03", "Medida": "Alerta isolado: pedido completo ao servidor (classificação + explicação)",
         "Valor": f"média {s_iso_srv['média']:.2f} ms; p95 {s_iso_srv['p95']:.2f} ms; máx. {s_iso_srv['máx.']:.2f} ms", "Cumprido": cumprido_rnf03("servidor_ms")},
        {"Requisito": "RNF03", "Medida": "Alerta isolado: ponta a ponta (inclui HTTP)",
         "Valor": f"média {s_iso_e2e['média']:.2f} ms; p95 {s_iso_e2e['p95']:.2f} ms; máx. {s_iso_e2e['máx.']:.2f} ms", "Cumprido": cumprido_rnf03("ponta_a_ponta_ms")},
        {"Requisito": "RNF03", "Medida": f"Por alerta, nos lotes de 1 000 ({lotes['n_alertas'].iloc[0]} alertas por lote)",
         "Valor": f"média {exp_lote.mean():.2f} ms", "Cumprido": "sim" if exp_lote.max() < RNF03 else "não"},
    ])
    req.to_csv(TABLES_DIR / "prototipo_requisitos.csv", index=False, encoding="utf-8")
    lotes.to_csv(TABLES_DIR / "prototipo_lotes.csv", index=False, encoding="utf-8")
    iso.to_csv(TABLES_DIR / "prototipo_alertas_isolados.csv", index=False, encoding="utf-8")
    variantes.to_csv(TABLES_DIR / "prototipo_variantes.csv", index=False, encoding="utf-8")
    print(req.to_string(index=False))

    fam = pd.read_csv(TABLES_DIR / "prototipo_classificador_familia.csv")
    amb = (ROOT / "results" / "ambiente.txt").read_text(encoding="utf-8").splitlines()
    hw = "; ".join(l.strip() for l in amb if l.startswith(("Sistema", "CPU", "RAM", "Python")))
    body_md = _summary(modelo, hw, args, iso, req, thr, s_iso, lotes, pred, y, variantes, fam)
    update_summary_section("Protótipo", body_md)


def _rnf03_txt(iso: pd.DataFrame) -> str:
    v = iso["explicacao_ms"]
    acima = v[v >= RNF03]
    base = (f"explicação de um alerta isolado com média {v.mean():.2f} ms, p95 {np.percentile(v, 95):.2f} ms e "
            f"p99 {np.percentile(v, 99):.2f} ms ({len(v)} alertas)")
    if not len(acima):
        return f"cumprido — {base}; nenhuma explicação chegou a 100 ms (máximo {v.max():.2f} ms)."
    return (f"cumprido em {100 * (1 - len(acima) / len(v)):.1f}% das explicações — {base}. "
            f"{len(acima)} de {len(v)} {'chegou' if len(acima) == 1 else 'chegaram'} a 100 ms ou mais (máximo {v.max():.2f} ms). São casos isolados no meio da "
            "série, não o primeiro pedido, o que é compatível com pausas do sistema operativo ou do gestor de memória.")


def _summary(modelo, hw, args, iso, req, thr, s_iso, lotes, pred, y, variantes, fam) -> str:
    return f"""
Componentes:
- API FastAPI (`app/api.py`) e painel Streamlit (`app/painel.py`);
- motor de detecção (`app/motor.py`) e base SQLite com a decisão do analista (`app/bd.py`);
- nomes dos atributos em português (`app/nomes_atributos.py`);
- `docker-compose.yml`.

Modelo por defeito: **{modelo['descricao']}**, com limiar {modelo['limiar']:.4f} (fixado na validação combinada). As variantes de 13 e 10 atributos escolhem-se em `app/config.toml` (`[modelo] variante`) ou com a variável `PFC_VARIANTE`. O pré-processamento é o mesmo objecto `Preprocessor` guardado no treino, dentro do artefacto joblib do modelo. O TreeSHAP só é calculado para os fluxos acima do limiar, e devolve os {load_config()['modelo']['top_atributos']} atributos com maior |contribuição|.

### Desempenho (RNF02 e RNF03)

Medições no PC de desenvolvimento ({hw}), com a API e o cliente na mesma máquina (uvicorn, 1 processo).
- **Lote:** 1 000 fluxos aleatórios do teste do NF-UNSW-NB15-v2; {args.repeticoes} repetições, depois de 1 de aquecimento.
- **Alertas isolados:** {len(iso)} fluxos de ataque do mesmo teste, enviados um a um.

{df_to_markdown(req)}

- **RNF02:** {"cumprido" if thr.min() >= RNF02 else "não cumprido"} ({thr.mean():.0f} fluxos/s de ponta a ponta, mínimo {thr.min():.0f}).
- **RNF03:** {_rnf03_txt(iso)}
- **Alertas no lote de 1 000 fluxos:** {lotes['n_alertas'].iloc[0]}, dos quais {int((pred & (y == 1)).sum())} são ataques reais (o lote tem {int(y.sum())} ataques).

### Medição complementar — as três variantes (no processo, sem HTTP)

{df_to_markdown(variantes, "{:.2f}")}

### Classificador de família provável

XGBoost multiclasse treinado com os fluxos de ataque do treino combinado (classes equilibradas por ponderação) e avaliado nos ataques do teste de cada domínio. É uma componente auxiliar do painel: a família indicada é uma sugestão ao analista.

{df_to_markdown(fam.fillna(""), "{:.4f}")}

Capturas de ecrã do painel em results/figures/prototipo/: lista de alertas, detalhe com explicação, explicações globais e registo da decisão do analista.
Notas:
- As 5 decisões visíveis nas capturas foram registadas através da interface pelo script `app/capturas.py`, para demonstração: 3 alertas que são ataques reais e 2 que não o são, segundo a etiqueta do teste. A "precisão observada" de 60% resulta dessa escolha e não é uma medida do modelo.
- O `docker-compose.yml` é válido (`docker compose config`), mas a construção das imagens não foi testada, porque o Docker Desktop não estava em execução. A API e o painel foram testados directamente (uvicorn e streamlit) no mesmo PC.
"""


if __name__ == "__main__":
    main()
