"""Motor de detecção do protótipo: classificação + explicação TreeSHAP + família provável.

O pré-processamento é feito pelo MESMO objecto `Preprocessor` guardado no treino (artefacto joblib
em models/), carregado tal e qual; não há nenhuma reimplementação do pré-processamento aqui.
"""
import os
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # necessário para o joblib reconstruir o Preprocessor
from app.nomes_atributos import nome_pt  # noqa: E402

MODELS_DIR = ROOT / "models"
APP_DIR = MODELS_DIR / "app"
CONFIG_FILE = ROOT / "app" / "config.toml"

VARIANTS = {
    "completo": {"ficheiro": "B_COMB_XGB.joblib",
                 "descricao": "XGBoost combinado — conjunto completo (39 atributos)"},
    "estaveis_13": {"ficheiro": "V_estaveis_COMB_XGB.joblib",
                    "descricao": "XGBoost combinado — 13 atributos estáveis SHAP"},
    "estaveis_10": {"ficheiro": "V_estaveis_sem_ttl_porta_COMB_XGB.joblib",
                    "descricao": "XGBoost combinado — 10 atributos estáveis sem TTL/porta"},
}
FAMILY_FILE = "familia_COMB_XGB.joblib"
ID_FIELDS = ["id_fluxo", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT"]


def load_config() -> dict:
    cfg = tomllib.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    cfg["modelo"]["variante"] = os.environ.get("PFC_VARIANTE", cfg["modelo"]["variante"])
    cfg["armazenamento"]["bd"] = os.environ.get("PFC_BD", cfg["armazenamento"]["bd"])
    cfg["painel"]["api_url"] = os.environ.get("PFC_API_URL", cfg["painel"]["api_url"])
    if cfg["modelo"]["variante"] not in VARIANTS:
        raise ValueError(f"variante desconhecida: {cfg['modelo']['variante']} (válidas: {list(VARIANTS)})")
    return cfg


def load_variant(name: str) -> dict:
    return joblib.load(MODELS_DIR / VARIANTS[name]["ficheiro"])


@dataclass
class Resultado:
    probabilidades: np.ndarray
    alertas: list[dict]
    tempos_ms: dict = field(default_factory=dict)


class Motor:
    def __init__(self, variante: str = "completo", top: int = 5):
        self.variante = variante
        self.top = top
        art = load_variant(variante)
        self.preprocessor = art["preprocessor"]          # objecto guardado no treino
        self.model = art["model"]
        self.limiar = float(art["threshold"])
        self.f1_val = float(art["f1_val"])
        self.atributos = list(self.preprocessor.features_)
        self.explainer = shap.TreeExplainer(self.model)
        self.base = float(np.ravel(self.explainer.expected_value)[-1])
        fam = joblib.load(MODELS_DIR / FAMILY_FILE)
        self.fam_pre, self.fam_model, self.familias = fam["preprocessor"], fam["model"], fam["classes"]
        self.atributos_entrada = sorted(set(self.atributos) | set(self.fam_pre.features_))

    def info(self) -> dict:
        return {"variante": self.variante, "descricao": VARIANTS[self.variante]["descricao"],
                "atributos": self.atributos, "n_atributos": len(self.atributos), "limiar": self.limiar,
                "f1_macro_validacao": self.f1_val, "valor_base_shap": self.base,
                "atributos_obrigatorios": self.atributos_entrada}

    def analisar(self, fluxos: pd.DataFrame) -> Resultado:
        t0 = time.perf_counter()
        X = self.preprocessor.transform(fluxos)
        p = self.model.predict_proba(X)[:, 1]
        t1 = time.perf_counter()
        idx = np.flatnonzero(p >= self.limiar)
        alertas = []
        if len(idx):
            sv = self.explainer.shap_values(X[idx])
            sv = sv[1] if isinstance(sv, list) else sv
            fam_p = self.fam_model.predict_proba(self.fam_pre.transform(fluxos.iloc[idx]))
            valores = fluxos.iloc[idx][self.atributos].to_numpy(dtype=float)
            for j, i in enumerate(idx):
                order = np.argsort(-np.abs(sv[j]))[: self.top]
                k = int(np.argmax(fam_p[j]))
                alertas.append({
                    "indice": int(i), "probabilidade": float(p[i]),
                    "familia": self.familias[k], "prob_familia": float(fam_p[j, k]),
                    "top_atributos": [{"atributo": self.atributos[a], "nome_pt": nome_pt(self.atributos[a]),
                                       "valor": float(valores[j, a]), "contribuicao": float(sv[j, a])}
                                      for a in order],
                    "shap": {a: float(v) for a, v in zip(self.atributos, sv[j])},
                    "valores": {a: float(v) for a, v in zip(self.atributos, valores[j])},
                    "identificacao": {c: (None if pd.isna(fluxos.iloc[i].get(c)) else str(fluxos.iloc[i].get(c)))
                                      for c in ID_FIELDS if c in fluxos.columns},
                })
        t2 = time.perf_counter()
        return Resultado(p, alertas, {"classificacao": 1000 * (t1 - t0), "explicacao": 1000 * (t2 - t1)})


# --------------------------------------------------------------------------- texto
def fmt_num(v: float) -> str:
    if float(v).is_integer():
        return f"{int(v):,}".replace(",", " ")
    return f"{v:,.2f}".replace(",", " ").replace(".", ",")


def frase_explicativa(alerta: dict) -> str:
    """Frase em português a partir dos 3 atributos com maior contribuição SHAP."""
    partes = []
    for a in alerta["top_atributos"][:3]:
        efeito = "aumenta" if a["contribuicao"] > 0 else "reduz"
        nome = a["nome_pt"]
        nome = nome if nome[1:2].isupper() else nome[:1].lower() + nome[1:]  # mantém siglas (TTL, TCP…)
        partes.append(f"{nome} = {fmt_num(a['valor'])} ({efeito} a suspeita)")
    lista = "; ".join(partes[:-1]) + (" e " if len(partes) > 1 else "") + partes[-1]
    return (f"Fluxo classificado como ataque com probabilidade {alerta['probabilidade']:.1%}".replace(".", ",")
            + f"; família provável: {alerta['familia']} ({alerta['prob_familia']:.0%}). "
            + f"Os factores que mais pesaram na decisão foram: {lista}.")
