"""Treino e avaliação dos modelos de detecção (Cenário A — secção 5.3.1).

Funções reutilizáveis pelo Cenário B (notebooks/03_cenario_B.ipynb): carregamento das partições,
pontuação de um artefacto, escolha do limiar, métricas com IC bootstrap e recall por família.

Uso:  python src/train_eval.py                     (Cenário A, todos os domínios e modelos)
      python src/train_eval.py --domains UNSW --models XGB LGBM
      python src/train_eval.py --summary-only      (só refaz tabelas/figuras/resumo)
"""
import argparse
import json
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import (FAMILIES, FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, SEED, TABLES_DIR,
                    TARGET_ATTACK, TARGET_BINARY, TARGET_FAMILY)
from preprocess import Preprocessor, model_features
from utils import ResourceMonitor, df_to_markdown, update_summary_section

warnings.filterwarnings("ignore", category=UserWarning)

DOMAINS = {"UNSW": "NF-UNSW-NB15-v2", "CIC2018": "NF-CSE-CIC-IDS2018-v2"}
DOMAIN_SHORT = {"UNSW": "UNSW", "CIC2018": "CIC-2018"}
MODEL_NAMES = {"LR": "Regressão Logística", "DT": "Árvore de Decisão", "RF": "Random Forest",
               "XGB": "XGBoost", "LGBM": "LightGBM", "MLP": "MLP", "IF": "Isolation Forest"}
DOMAIN_COL = "Dominio"    # só existe no conjunto combinado (Cenário B)
TUNE_N = 300_000          # treino da procura aleatória: amostra estratificada do treino
BOOTSTRAP = 1_000
TIMING_N = 100_000        # fluxos usados para medir o tempo de inferência
CACHE_DIR = RESULTS_DIR / "cache"
NOTES_DIR = RESULTS_DIR / "notas"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MON = ResourceMonitor()


# --------------------------------------------------------------------------- dados
def load_split(domain: str, part: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / f"{domain}_{part}.parquet")


def load_inedito(domain: str) -> np.ndarray:
    return pd.read_parquet(PROCESSED_DIR / f"{domain}_test_inedito.parquet")["teste_inedito"].to_numpy()


def stratified_subsample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Amostra estratificada por Attack (e por domínio, se existir a coluna DOMAIN_COL)."""
    if len(df) <= n:
        return df
    key = df[TARGET_ATTACK].astype(str)
    if DOMAIN_COL in df.columns:
        key = df[DOMAIN_COL].astype(str) + "|" + key
    strat = key.where(key.map(key.value_counts()) >= 2, "_raras")
    sub, _ = train_test_split(df, train_size=n, stratify=strat, random_state=SEED)
    return sub


def balanced_weights(y: np.ndarray) -> np.ndarray:
    pos = y.mean()
    return np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)).astype(np.float32)


# --------------------------------------------------------------------------- modelos
def model_specs(pos_weight: float) -> dict:
    """(construtor, espaço de procura, n.º de combinações) por modelo."""
    return {
        "LR": (lambda p: make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=500, class_weight="balanced", **p)),
               {"C": [1e-3, 1e-2, 0.1, 1, 10, 100]}, 6),
        "DT": (lambda p: DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **p),
               {"max_depth": [6, 8, 10, 12, 16, 20, None], "min_samples_leaf": [1, 5, 20, 50, 100],
                "criterion": ["gini", "entropy"]}, 20),
        "RF": (lambda p: RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                                                random_state=SEED, **p),
               {"n_estimators": [100, 200], "max_depth": [12, 16, 20, 24], "min_samples_leaf": [1, 2, 5],
                "max_features": ["sqrt", 0.3], "max_samples": [0.2, 0.5]}, 10),
        "XGB": (lambda p: XGBClassifier(tree_method="hist", scale_pos_weight=pos_weight, n_jobs=-1,
                                        random_state=SEED, eval_metric="logloss", **p),
                {"n_estimators": [200, 400, 600], "max_depth": [4, 6, 8, 10],
                 "learning_rate": [0.03, 0.1, 0.2], "subsample": [0.7, 0.9, 1.0],
                 "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 5, 10]}, 20),
        "LGBM": (lambda p: LGBMClassifier(scale_pos_weight=pos_weight, subsample_freq=1, n_jobs=-1,
                                          random_state=SEED, verbose=-1, **p),
                 {"n_estimators": [200, 400, 600], "num_leaves": [31, 63, 127, 255],
                  "learning_rate": [0.03, 0.1, 0.2], "subsample": [0.7, 0.9, 1.0],
                  "colsample_bytree": [0.6, 0.8, 1.0], "min_child_samples": [20, 50, 100]}, 20),
        "MLP": (lambda p: make_pipeline(StandardScaler(), MLPClassifier(
            early_stopping=True, max_iter=50, n_iter_no_change=5, random_state=SEED, **p)),
                {"hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)], "alpha": [1e-5, 1e-4, 1e-3],
                 "learning_rate_init": [1e-3, 3e-3], "batch_size": [512, 1024]}, 8),
        "IF": (lambda p: IsolationForest(n_jobs=-1, random_state=SEED, **p),
               {"n_estimators": [100, 200, 300], "max_samples": [256, 1024, 4096],
                "max_features": [0.5, 0.75, 1.0]}, 10),
    }


def fit_model(key: str, est, X: np.ndarray, y: np.ndarray):
    """Ajusta com ponderação de classes aplicada só ao treino; IF só vê tráfego benigno."""
    if key == "IF":
        est.fit(X[y == 0])
    elif key == "MLP":
        est.fit(X, y, mlpclassifier__sample_weight=balanced_weights(y))
    else:
        est.fit(X, y)
    return est


def raw_score(key: str, est, X: np.ndarray) -> np.ndarray:
    """Pontuação de ataque: probabilidade (supervisionados) ou anomalia (IF; maior = mais anómalo)."""
    if key == "IF":
        return -est.score_samples(X)
    return est.predict_proba(X)[:, 1]


def score(artifact: dict, df: pd.DataFrame) -> np.ndarray:
    """Pontua um DataFrame de fluxos com um artefacto guardado (pré-processador + modelo)."""
    return raw_score(artifact["key"], artifact["model"], artifact["preprocessor"].transform(df))


# --------------------------------------------------------------------------- métricas
def best_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Limiar (prever ataque se s >= limiar) que maximiza o F1 macro."""
    order = np.argsort(-s, kind="stable")
    ss, ys = s[order], y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[ss[1:] != ss[:-1], True]
    tp, fp, thr = tp[last], fp[last], ss[last]
    P, N = ys.sum(), len(ys) - ys.sum()
    fn, tn = P - tp, N - fp
    f1m = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2
    i = int(np.argmax(f1m))
    return float(thr[i]), float(f1m[i])


def _from_cells(tp, fp, fn, tn) -> dict:
    tp, fp, fn, tn = (np.asarray(v, dtype="float64") for v in (tp, fp, fn, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        f1p = 2 * tp / (2 * tp + fp + fn)
        f1n = 2 * tn / (2 * tn + fn + fp)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return {"f1_macro": (np.nan_to_num(f1p) + np.nan_to_num(f1n)) / 2,
                "fpr": fp / (fp + tn), "recall": tp / (tp + fn),
                "mcc": np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0),
                "acc": (tp + tn) / (tp + fp + fn + tn)}


def evaluate(y: np.ndarray, s: np.ndarray, thr: float, seed: int = SEED) -> dict:
    """Métricas no limiar fixo + IC 95% bootstrap (F1 macro, FPR, MCC).

    Estas métricas só dependem da matriz de confusão, por isso a reamostragem bootstrap das
    linhas é equivalente (e exacta) a amostrar as 4 células de uma multinomial.
    """
    pred = s >= thr
    tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
    n = tp + fp + fn + tn
    m = {k: float(v) for k, v in _from_cells(tp, fp, fn, tn).items()}
    draws = np.random.default_rng(seed).multinomial(n, np.array([tp, fp, fn, tn]) / n, size=BOOTSTRAP)
    boot = _from_cells(*draws.T)
    for k in ("f1_macro", "fpr", "mcc", "recall"):
        lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
        m[f"{k}_lo"], m[f"{k}_hi"] = float(lo), float(hi)
    both = 0 < y.sum() < len(y)
    m["pr_auc"] = float(average_precision_score(y, s)) if both else np.nan
    m["roc_auc"] = float(roc_auc_score(y, s)) if both else np.nan
    m.update(n=n, tp=tp, fp=fp, fn=fn, tn=tn)
    return m


def pr_auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    """IC 95% da PR-AUC (precisão média) por bootstrap de Poisson (pesos ~ Poisson(1) por fluxo).

    A ordenação das pontuações é feita uma vez; cada réplica só recalcula as somas acumuladas.
    """
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order].astype(np.float64), s[order]
    last = np.r_[ss[1:] != ss[:-1], True]
    rng = np.random.default_rng(seed)
    out = np.full(n_boot, np.nan)
    for b in range(n_boot):
        w = rng.poisson(1.0, len(ys))
        tp, fp = np.cumsum(w * ys)[last], np.cumsum(w * (1 - ys))[last]
        if tp[-1] > 0:
            prec = tp / np.maximum(tp + fp, 1)
            out[b] = np.sum(np.diff(np.r_[0.0, tp / tp[-1]]) * prec)
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_ext(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    """`evaluate` + IC 95% da PR-AUC."""
    m = evaluate(y, s, thr)
    if 0 < y.sum() < len(y):
        m["pr_auc_lo"], m["pr_auc_hi"] = pr_auc_ci(y, s)
    return m


def family_recall(df: pd.DataFrame, s: np.ndarray, thr: float, mask: np.ndarray | None = None) -> pd.Series:
    """Recall por família (taxa de detecção); para Benigno é a taxa de verdadeiros negativos."""
    fam = df[TARGET_FAMILY].astype(str).to_numpy()
    pred = s >= thr
    if mask is not None:
        fam, pred = fam[mask], pred[mask]
    out = {}
    for f in FAMILIES:
        sel = fam == f
        if sel.any():
            out[f] = float((~pred[sel]).mean() if f == "Benigno" else pred[sel].mean())
    return pd.Series(out)


def time_inference(artifact: dict, df: pd.DataFrame) -> float:
    """Tempo médio por fluxo (µs), incluindo o pré-processamento, em lote."""
    sub = df.sample(n=min(TIMING_N, len(df)), random_state=SEED)
    score(artifact, sub.iloc[:1000])  # aquecimento
    t0 = time.perf_counter()
    score(artifact, sub)
    return (time.perf_counter() - t0) / len(sub) * 1e6


# --------------------------------------------------------------------------- Cenário A
def tune_and_fit(domain: str, key: str, pre: Preprocessor, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    y_tr = train[TARGET_BINARY].to_numpy()
    y_val = val[TARGET_BINARY].to_numpy()
    X_val = pre.transform(val)
    builder, space, n_iter = model_specs(float((y_tr == 0).sum() / (y_tr == 1).sum()))[key]

    sub = stratified_subsample(train, TUNE_N)
    X_sub, y_sub = pre.transform(sub), sub[TARGET_BINARY].to_numpy()
    trials = []
    for i, params in enumerate(ParameterSampler(space, n_iter=n_iter, random_state=SEED)):
        t0 = time.perf_counter()
        est = fit_model(key, builder(params), X_sub, y_sub)
        thr, f1 = best_threshold(y_val, raw_score(key, est, X_val))
        trials.append({"params": params, "f1_val": f1, "s": time.perf_counter() - t0})
        MON.log(f"  {domain}/{key} [{i + 1}/{n_iter}] F1val={f1:.4f} {params}")
    best = max(trials, key=lambda t: t["f1_val"])

    # re-treino com o treino completo e novo limiar na validação
    t0 = time.perf_counter()
    X_tr = pre.transform(train)
    est = fit_model(key, builder(best["params"]), X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    del X_tr
    thr, f1_val = best_threshold(y_val, raw_score(key, est, X_val))
    return {"key": key, "domain": domain, "preprocessor": pre, "model": est, "threshold": thr,
            "params": best["params"], "f1_val": f1_val, "f1_val_tuning": best["f1_val"],
            "fit_seconds": fit_s, "tuning_seconds": sum(t["s"] for t in trials), "n_trials": len(trials)}


def artifact_path(domain: str, key: str, prefix: str = "A") -> str:
    return MODELS_DIR / f"{prefix}_{domain}_{key}.joblib"


def run_domain(domain: str, keys: list[str]) -> None:
    MON.log(f"{domain}: carregar partições")
    train, val, test = load_split(domain, "train"), load_split(domain, "val"), load_split(domain, "test")
    inedito = load_inedito(domain)
    pre = Preprocessor().fit(train)
    joblib.dump(pre, MODELS_DIR / "preprocessador.joblib")
    y_te = test[TARGET_BINARY].to_numpy()

    for key in keys:
        cache = CACHE_DIR / f"A_{domain}_{key}.json"
        if cache.exists():
            MON.log(f"{domain}/{key}: já avaliado (cache) — a saltar")
            continue
        MON.log(f"{domain}/{key}: procura aleatória")
        art = tune_and_fit(domain, key, pre, train, val)
        joblib.dump(art, artifact_path(domain, key))
        s = score(art, test)
        full = evaluate(y_te, s, art["threshold"])
        ined = evaluate(y_te[inedito], s[inedito], art["threshold"])
        row = {"domain": domain, "key": key, "params": art["params"], "threshold": art["threshold"],
               "f1_val": art["f1_val"], "fit_seconds": art["fit_seconds"],
               "tuning_seconds": art["tuning_seconds"], "n_trials": art["n_trials"],
               "us_per_flow": time_inference(art, test), "test": full, "inedito": ined,
               "family_recall": family_recall(test, s, art["threshold"]).to_dict(),
               "family_recall_inedito": family_recall(test, s, art["threshold"], inedito).to_dict()}
        np.save(CACHE_DIR / f"A_{domain}_{key}_scores.npy", s.astype(np.float32))
        cache.write_text(json.dumps(row, default=str, indent=1), encoding="utf-8")
        MON.log(f"{domain}/{key}: F1 macro teste={full['f1_macro']:.4f} inédito={ined['f1_macro']:.4f} "
                f"FPR={full['fpr']:.5f} limiar={art['threshold']:.4g}")


# --------------------------------------------------------------------------- tabelas e figuras
def load_results(prefix: str = "A") -> list[dict]:
    rows = []
    for domain in DOMAINS:
        for key in MODEL_NAMES:
            f = CACHE_DIR / f"{prefix}_{domain}_{key}.json"
            if f.exists():
                rows.append(json.loads(f.read_text(encoding="utf-8")))
    return rows


def results_table(rows: list[dict]) -> pd.DataFrame:
    out = []
    for r in rows:
        t, i = r["test"], r["inedito"]
        out.append({
            "Dominio": DOMAIN_SHORT[r["domain"]], "Modelo": MODEL_NAMES[r["key"]], "key": r["key"],
            "F1 macro (val)": r["f1_val"], "Limiar": r["threshold"],
            "F1 macro": t["f1_macro"], "F1 macro IC inf": t["f1_macro_lo"], "F1 macro IC sup": t["f1_macro_hi"],
            "FPR": t["fpr"], "FPR IC inf": t["fpr_lo"], "FPR IC sup": t["fpr_hi"],
            "Recall ataque": t["recall"], "PR-AUC": t["pr_auc"], "ROC-AUC": t["roc_auc"],
            "MCC": t["mcc"], "MCC IC inf": t["mcc_lo"], "MCC IC sup": t["mcc_hi"], "Acuracia": t["acc"],
            "F1 macro (inedito)": i["f1_macro"], "F1 macro IC inf (inedito)": i["f1_macro_lo"],
            "F1 macro IC sup (inedito)": i["f1_macro_hi"], "FPR (inedito)": i["fpr"],
            "Recall ataque (inedito)": i["recall"], "PR-AUC (inedito)": i["pr_auc"], "MCC (inedito)": i["mcc"],
            "Fluxos teste": t["n"], "Fluxos inedito": i["n"],
            "Delta F1 macro inedito-completo (pp)": 100 * (i["f1_macro"] - t["f1_macro"]),
            "Tempo inferencia (us/fluxo)": r["us_per_flow"], "Tempo treino final (s)": r["fit_seconds"],
            "Tempo procura (s)": r["tuning_seconds"],
        })
    return pd.DataFrame(out)


def best_keys(tab: pd.DataFrame, n: int = 1) -> dict:
    """Melhores modelos por domínio, ordenados pelo F1 macro na VALIDAÇÃO (o teste não escolhe)."""
    return {d: tab[tab["Dominio"] == DOMAIN_SHORT[d]].sort_values("F1 macro (val)", ascending=False)["key"]
            .head(n).tolist() for d in DOMAINS}


def plot_best(domain: str, key: str) -> None:
    art = joblib.load(artifact_path(domain, key))
    test = load_split(domain, "test")
    y = test[TARGET_BINARY].to_numpy()
    s = np.load(CACHE_DIR / f"A_{domain}_{key}_scores.npy")
    pred = s >= art["threshold"]
    cm = np.array([[np.sum(~pred & (y == 0)), np.sum(pred & (y == 0))],
                   [np.sum(~pred & (y == 1)), np.sum(pred & (y == 1))]])
    title = f"{MODEL_NAMES[key]} — {DOMAINS[domain]}"

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({100 * norm[i, j]:.2f}%)".replace(",", " "), ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["Benigno", "Ataque"]); ax.set_yticks([0, 1], ["Benigno", "Ataque"])
    ax.set_xlabel("Classe prevista"); ax.set_ylabel("Classe real")
    ax.set_title(f"Matriz de confusão\n{title}", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / f"cenario_A_{domain}_matriz_confusao.png", dpi=200); plt.close(fig)

    prec, rec, _ = precision_recall_curve(y, s)
    tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot(rec, prec, lw=1.8, label=f"PR-AUC = {average_precision_score(y, s):.4f}")
    ax.scatter([tp / y.sum()], [tp / max(tp + fp, 1)], color="red", zorder=3, label="Limiar escolhido (validação)")
    ax.axhline(y.mean(), ls="--", color="grey", lw=1, label=f"Referência aleatória ({y.mean():.3f})")
    ax.set_xlabel("Recall (taxa de detecção)"); ax.set_ylabel("Precisão")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.02); ax.legend(loc="lower left", fontsize=9)
    ax.set_title(f"Curva Precisão-Recall\n{title}", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / f"cenario_A_{domain}_curva_PR.png", dpi=200); plt.close(fig)


def write_tables(rows: list[dict]) -> pd.DataFrame:
    tab = results_table(rows)
    tab.drop(columns="key").to_csv(TABLES_DIR / "cenario_A.csv", index=False, encoding="utf-8")
    hp = pd.DataFrame([{"Dominio": DOMAIN_SHORT[r["domain"]], "Modelo": MODEL_NAMES[r["key"]],
                        "Hiperparametros": json.dumps(r["params"]), "Limiar": r["threshold"],
                        "F1 macro (val)": r["f1_val"], "Combinacoes testadas": r["n_trials"]} for r in rows])
    hp.to_csv(TABLES_DIR / "hiperparametros.csv", index=False, encoding="utf-8")
    return tab


def write_summary(rows: list[dict], tab: pd.DataFrame) -> None:
    ci = lambda r, k, d=4: f"{r[k]:.{d}f} [{r[k + ' IC inf']:.{d}f}; {r[k + ' IC sup']:.{d}f}]"
    top3, fams = [], []
    best = best_keys(tab, 3)
    for d, keys in best.items():
        for k in keys:
            r = tab[(tab["Dominio"] == DOMAIN_SHORT[d]) & (tab["key"] == k)].iloc[0]
            top3.append({"Domínio": r["Dominio"], "Modelo": r["Modelo"], "F1 macro [IC 95%]": ci(r, "F1 macro"),
                         "FPR [IC 95%]": f"{r['FPR']:.5f} [{r['FPR IC inf']:.5f}; {r['FPR IC sup']:.5f}]",
                         "PR-AUC": f"{r['PR-AUC']:.4f}", "MCC [IC 95%]": ci(r, "MCC"),
                         "F1 macro inédito [IC 95%]": f"{r['F1 macro (inedito)']:.4f} [{r['F1 macro IC inf (inedito)']:.4f}; {r['F1 macro IC sup (inedito)']:.4f}]",
                         "Δ F1 inédito − completo (pp)": f"{r['Delta F1 macro inedito-completo (pp)']:+.2f}"})
        rr = next(x for x in rows if x["domain"] == d and x["key"] == keys[0])
        for f in FAMILIES:
            if f in rr["family_recall"]:
                fams.append({"Domínio": DOMAIN_SHORT[d], "Modelo": MODEL_NAMES[keys[0]], "Família": f,
                             "Recall (teste completo)": rr["family_recall"][f],
                             "Recall (teste inédito)": rr["family_recall_inedito"].get(f, np.nan)})

    side = tab[["Dominio", "Modelo", "F1 macro", "F1 macro (inedito)", "Delta F1 macro inedito-completo (pp)",
                "FPR", "FPR (inedito)", "Recall ataque", "Recall ataque (inedito)", "MCC", "MCC (inedito)",
                "Fluxos teste", "Fluxos inedito"]].copy()
    side.columns = ["Domínio", "Modelo", "F1 macro (completo)", "F1 macro (inédito)", "Δ F1 (pp)", "FPR (completo)",
                    "FPR (inédito)", "Recall (completo)", "Recall (inédito)", "MCC (completo)", "MCC (inédito)",
                    "Fluxos teste", "Fluxos inéditos"]
    full = tab[["Dominio", "Modelo", "F1 macro (val)", "Limiar", "F1 macro", "FPR", "Recall ataque", "PR-AUC",
                "ROC-AUC", "MCC", "Acuracia", "Tempo inferencia (us/fluxo)", "Tempo treino final (s)"]].copy()
    full.columns = ["Domínio", "Modelo", "F1 macro (val)", "Limiar", "F1 macro", "FPR", "Recall ataque", "PR-AUC",
                    "ROC-AUC", "MCC", "Acurácia", "Inferência (µs/fluxo)", "Treino final (s)"]

    notes = NOTES_DIR / "cenario_A.md"
    obs = notes.read_text(encoding="utf-8").strip() if notes.exists() else "_(por preencher)_"
    best1 = {d: MODEL_NAMES[k[0]] for d, k in best.items()}
    body = f"""
Classificação binária (Label). Procura aleatória de hiperparâmetros (até 20 combinações por modelo) com modelos treinados numa amostra estratificada de {TUNE_N:,} fluxos do treino e avaliados na validação completa (critério: F1 macro no melhor limiar); a melhor combinação foi re-treinada com o treino completo e o limiar final foi fixado na validação. Ponderação de classes só no treino. Isolation Forest treinado apenas com o tráfego benigno do treino. IC 95% por bootstrap ({BOOTSTRAP:,} reamostragens). Os "melhores modelos" são escolhidos pelo F1 macro na **validação**, não no teste. *Teste inédito* = fluxos de teste cujo vector de atributos não aparece no treino (ver "Preparação dos dados").

### Três melhores modelos por domínio

{df_to_markdown(pd.DataFrame(top3))}

### Teste completo vs. teste inédito (todos os modelos)

{df_to_markdown(side, "{:.4f}")}

### Recall por família harmonizada — melhor modelo ({", ".join(f"{DOMAIN_SHORT[d]}: {m}" for d, m in best1.items())})

Para *Benigno*, o valor é a taxa de verdadeiros negativos (1 − FPR).

{df_to_markdown(pd.DataFrame(fams), "{:.4f}")}

Figuras: results/figures/cenario_A_<domínio>_matriz_confusao.png e results/figures/cenario_A_<domínio>_curva_PR.png. Hiperparâmetros e limiares: results/tables/hiperparametros.csv.

### Observações

{obs}

### Anexo — tabela completa (results/tables/cenario_A.csv)

{df_to_markdown(full, "{:.4f}")}
"""
    update_summary_section("Cenário A", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS))
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        for d in args.domains:
            run_domain(d, args.models)
    rows = load_results("A")
    tab = write_tables(rows)
    for d, k in best_keys(tab).items():
        if k:
            plot_best(d, k[0])
    write_summary(rows, tab)
    MON.log(f"Concluído. Tempo total {MON.elapsed() / 60:.1f} min; pico de memória {MON.peak_gb():.2f} GB")


if __name__ == "__main__":
    main()
