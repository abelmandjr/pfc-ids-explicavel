"""API do protótipo (FastAPI).

Arranque:  uvicorn app.api:app --port 8000        (a partir da raiz do projecto)
Variante:  config.toml [modelo] variante, ou variável de ambiente PFC_VARIANTE

POST /analisar                 recebe fluxos NetFlow v2 em JSON; devolve as probabilidades e, para os fluxos
                               acima do limiar, a família provável e os 5 atributos com maior contribuição SHAP
GET  /alertas                  lista os alertas guardados (filtros: desde, ate, familia, prob_min, decisao)
GET  /alertas/{id}             detalhe de um alerta (inclui todas as contribuições SHAP)
POST /alertas/{id}/decisao     regista a decisão do analista (verdadeiro/falso positivo)
GET  /modelo                   variante carregada, atributos, limiar
GET  /explicacao-global        importância SHAP global da variante carregada
GET  /saude                    verificação de funcionamento
"""
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app import bd
from app.motor import APP_DIR, Motor, frase_explicativa, load_config

STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg = load_config()
    STATE["cfg"] = cfg
    STATE["motor"] = Motor(cfg["modelo"]["variante"], cfg["modelo"]["top_atributos"])
    STATE["con"] = bd.ligar(cfg["armazenamento"]["bd"])
    yield
    STATE["con"].close()


app = FastAPI(title="PFC — Detecção explicável de intrusões", version="1.0", lifespan=lifespan)


class PedidoAnalise(BaseModel):
    fluxos: list[dict[str, Any]] = Field(..., min_length=1,
                                         description="Fluxos com os atributos NetFlow v2 (nomes do NF-v2). "
                                                     "Campos opcionais de identificação: id_fluxo, IPV4_SRC_ADDR, "
                                                     "IPV4_DST_ADDR, L4_SRC_PORT.")


class Decisao(BaseModel):
    decisao: Literal["verdadeiro positivo", "falso positivo"]
    analista: str | None = None
    nota: str | None = None


@app.get("/saude")
def saude():
    m = STATE["motor"]
    return {"estado": "ok", "variante": m.variante, "limiar": m.limiar}


@app.get("/modelo")
def modelo():
    return STATE["motor"].info()


@app.get("/explicacao-global")
def explicacao_global():
    f = APP_DIR / f"global_{STATE['motor'].variante}.csv"
    if not f.exists():
        raise HTTPException(404, "Explicação global não calculada (correr app/preparar_modelos.py).")
    return pd.read_csv(f).to_dict(orient="records")


@app.post("/analisar")
def analisar(pedido: PedidoAnalise, guardar: bool = Query(True, description="guardar os alertas na base de dados")):
    m = STATE["motor"]
    t0 = time.perf_counter()
    df = pd.DataFrame(pedido.fluxos)
    em_falta = [c for c in m.atributos_entrada if c not in df.columns]
    if em_falta:
        raise HTTPException(422, f"Atributos em falta: {em_falta}")
    res = m.analisar(df)
    t1 = time.perf_counter()
    ids = bd.inserir_alertas(STATE["con"], res.alertas, m.variante, m.limiar, m.base) if guardar else [None] * len(res.alertas)
    t2 = time.perf_counter()
    alertas = [{"id": i, "indice": a["indice"], "probabilidade": a["probabilidade"], "familia": a["familia"],
                "prob_familia": a["prob_familia"], "top_atributos": a["top_atributos"],
                "explicacao": frase_explicativa(a)} for i, a in zip(ids, res.alertas)]
    n = len(df)
    return {
        "variante": m.variante, "limiar": m.limiar, "n_fluxos": n, "n_alertas": len(alertas),
        "probabilidades": [round(float(p), 6) for p in res.probabilidades],
        "alertas": alertas,
        "tempos_ms": {**{k: round(v, 3) for k, v in res.tempos_ms.items()},
                      "armazenamento": round(1000 * (t2 - t1), 3),
                      "total_servidor": round(1000 * (t2 - t0), 3),
                      "explicacao_por_alerta": round(res.tempos_ms["explicacao"] / len(alertas), 3) if alertas else None},
    }


@app.get("/alertas")
def alertas(desde: str | None = None, ate: str | None = None, familia: list[str] | None = Query(None),
            prob_min: float = 0.0, decisao: str | None = None, limite: int = 5000):
    rows = bd.listar(STATE["con"], desde, ate, familia, prob_min, decisao, limite)
    for r in rows:
        r.pop("shap"); r.pop("valores")
    return rows


@app.get("/alertas/{alerta_id}")
def alerta(alerta_id: int):
    a = bd.obter(STATE["con"], alerta_id)
    if not a:
        raise HTTPException(404, "Alerta não encontrado")
    a["explicacao"] = frase_explicativa(a)
    return a


@app.post("/alertas/{alerta_id}/decisao")
def decisao(alerta_id: int, d: Decisao):
    if not bd.decidir(STATE["con"], alerta_id, d.decisao, d.analista, d.nota):
        raise HTTPException(404, "Alerta não encontrado")
    return bd.obter(STATE["con"], alerta_id) | {"explicacao": None}
