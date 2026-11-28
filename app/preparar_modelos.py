"""Prepara os artefactos do protótipo (executar uma vez, antes de arrancar a API).

1. Variante "estáveis sem TTL/porta" (10 atributos) do XGBoost combinado — a única das três variantes
   do pré-registo que ainda não tinha modelo treinado. Mesmos hiperparâmetros do XGBoost combinado,
   limiar fixado na validação combinada.
2. Classificador de família (XGBoost multiclasse) para a "família provável" de cada alerta: treinado
   só com os fluxos de ataque do treino combinado, avaliado nos ataques do teste combinado.
3. Explicações globais (|SHAP| médio e beeswarm) de cada variante, para a página do painel.

Uso:  python app/preparar_modelos.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import classification_report, f1_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import explain as ex  # noqa: E402
import train_eval as te  # noqa: E402
from app.motor import VARIANTS, APP_DIR, load_variant  # noqa: E402
from app.nomes_atributos import nome_pt  # noqa: E402
from config import FAMILIES, MODELS_DIR, SEED, TABLES_DIR, TARGET_BINARY, TARGET_FAMILY  # noqa: E402

ATTACK_FAMILIES = [f for f in FAMILIES if f != "Benigno"]
N_GLOBAL = 4_000


def train_variant_10() -> None:
    path = MODELS_DIR / VARIANTS["estaveis_10"]["ficheiro"]
    if path.exists():
        print(f"já existe: {path.name}")
        return
    feats = json.loads((MODELS_DIR / "atributos_cenario_C.json").read_text(encoding="utf-8"))["estaveis_sem_ttl_porta"]["atributos"]
    train, val = ex.load_train_val("COMB")
    params = ex.load_artifact("COMB", "XGB")["params"]
    art = ex.fit_variant("XGB", feats, params, train, val, "COMB")
    joblib.dump(art, path)
    print(f"{path.name}: {len(feats)} atributos, F1 macro val. combinada = {art['f1_val']:.4f}, limiar = {art['threshold']:.4f}")


def train_family() -> pd.DataFrame:
    path = MODELS_DIR / "familia_COMB_XGB.joblib"
    out = TABLES_DIR / "prototipo_classificador_familia.csv"
    if path.exists() and out.exists():
        print(f"já existe: {path.name}")
        return pd.read_csv(out)
    pre = joblib.load(MODELS_DIR / "preprocessador.joblib")
    train, _ = ex.load_train_val("COMB")
    train = train[train[TARGET_BINARY] == 1]
    y = train[TARGET_FAMILY].astype(str).map(ATTACK_FAMILIES.index).to_numpy()
    w = (len(y) / (len(ATTACK_FAMILIES) * np.bincount(y, minlength=len(ATTACK_FAMILIES))))[y]  # classes equilibradas
    params = ex.load_artifact("COMB", "XGB")["params"]
    model = XGBClassifier(tree_method="hist", objective="multi:softprob", n_jobs=-1, random_state=SEED, **params)
    model.fit(pre.transform(train), y, sample_weight=w)
    joblib.dump({"preprocessor": pre, "model": model, "classes": ATTACK_FAMILIES}, path)
    rows = []
    for d in ex.TESTS:
        test = te.load_split(d, "test")
        test = test[test[TARGET_BINARY] == 1]
        yt = test[TARGET_FAMILY].astype(str).map(ATTACK_FAMILIES.index).to_numpy()
        yp = model.predict(pre.transform(test))
        rep = classification_report(yt, yp, labels=range(len(ATTACK_FAMILIES)), target_names=ATTACK_FAMILIES,
                                    output_dict=True, zero_division=0)
        for f in ATTACK_FAMILIES:
            if rep[f]["support"]:
                rows.append({"Teste": te.DOMAIN_SHORT[d], "Família": f, "Precisão": rep[f]["precision"],
                             "Recall": rep[f]["recall"], "F1": rep[f]["f1-score"], "Ataques": int(rep[f]["support"])})
        rows.append({"Teste": te.DOMAIN_SHORT[d], "Família": "F1 macro (famílias presentes)",
                     "F1": f1_score(yt, yp, labels=np.unique(yt), average="macro"), "Ataques": len(yt)})
    tab = pd.DataFrame(rows)
    tab.to_csv(out, index=False, encoding="utf-8")
    print(tab.round(4).to_string(index=False))
    return tab


def global_explanations() -> None:
    sample = pd.concat([ex.balanced_sample(te.load_split(d, "test"), N_GLOBAL // 2) for d in ex.TESTS])
    for name in VARIANTS:
        out = APP_DIR / f"global_{name}.csv"
        if out.exists():
            continue
        art = load_variant(name)
        feats = art["preprocessor"].features_
        X = art["preprocessor"].transform(sample)
        v, base = ex.tree_shap(art, X)
        imp = pd.DataFrame({"atributo": feats, "nome_pt": [nome_pt(f) for f in feats],
                            "shap_medio_abs": np.abs(v).mean(0)}).sort_values("shap_medio_abs", ascending=False)
        imp.to_csv(out, index=False, encoding="utf-8")
        e = shap.Explanation(values=v, base_values=np.full(len(v), base), data=X,
                             feature_names=[nome_pt(f) for f in feats])
        plt.figure()
        shap.plots.beeswarm(e, max_display=15, show=False, plot_size=(9, 6.5))
        fig = plt.gcf()
        fig.axes[0].set_xlabel("Contribuição para o log-odds de ataque (SHAP)")
        n = f"{len(X):,}".replace(",", " ")
        fig.axes[0].set_title(f"Explicação global — {VARIANTS[name]['descricao']}\n"
                              f"({n} fluxos de teste: metade benignos, metade ataques)", fontsize=10)
        labels = [t.get_text().replace("Sum of ", "Soma de ").replace("other features", "outros atributos")
                  for t in fig.axes[0].get_yticklabels()]
        fig.axes[0].set_yticks(fig.axes[0].get_yticks())
        fig.axes[0].set_yticklabels(labels)
        if len(fig.axes) > 1:
            fig.axes[-1].set_ylabel("Valor do atributo")
            fig.axes[-1].set_yticklabels(["Baixo", "Alto"])
        fig.savefig(APP_DIR / f"global_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"explicação global: {name}")


if __name__ == "__main__":
    APP_DIR.mkdir(parents=True, exist_ok=True)
    train_variant_10()
    train_family()
    global_explanations()
