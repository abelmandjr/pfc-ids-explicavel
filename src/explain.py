"""Explicabilidade (secções 5.4.1 a 5.4.4).

Etapas (cada uma guarda resultados em results/cache/explain e é saltada se já existir):
  1. SHAP global (TreeSHAP) do melhor modelo de árvores em cada domínio, sobre o teste.
  2. Estabilidade das importâncias entre domínios (Spearman, top-10 comum) para RF, XGBoost e LightGBM.
  3. Atributos estáveis: top-k SHAP comum aos dois domínios, calculado na VALIDAÇÃO (nunca no teste);
     k escolhido pelo F1 macro na validação combinada.
  4. Variantes de atributos re-treinadas e avaliadas nos Cenários A e B:
     completo | a priori (sem TTL e porta) | estáveis (limite superior) | sem TTL | sem porta.
  5. SHAP dos falsos negativos no Cenário B (o que empurra os ataques para "benigno").
  6. Fidelidade (substituição progressiva pelo valor mediano benigno).
  7. Explicações locais (waterfall por família + falso positivo) e comparação com LIME.

Uso:  python src/explain.py               (tudo)
      python src/explain.py --summary-only
"""
import argparse
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from statsmodels.stats.contingency_tables import mcnemar

import train_eval as te
from config import FAMILIES, FIGURES_DIR, MODELS_DIR, RESULTS_DIR, SEED, TABLES_DIR, TARGET_BINARY, TARGET_FAMILY
from preprocess import Preprocessor
from train_eval import DOMAIN_COL, DOMAIN_SHORT, MODEL_NAMES, MON, NOTES_DIR
from utils import df_to_markdown, update_summary_section

TREE_KEYS = ["RF", "XGB", "LGBM"]
N_SHAP = 5_000
N_SHAP_RF = 1_000            # TreeSHAP exacto na Random Forest é ~300x mais lento
K_CANDIDATES = [10, 15, 20]
N_FIDELITY = 500
N_RANDOM_ORDERS = 10
SPURIOUS = {"TTL": ["MIN_TTL", "MAX_TTL"], "porta": ["L4_DST_PORT"]}
TESTS = ["UNSW", "CIC2018"]
SOURCES = ["UNSW", "CIC2018", "COMB"]
EXP = RESULTS_DIR / "cache" / "explain"
WF_DIR = FIGURES_DIR / "waterfall"
for _d in (EXP, WF_DIR):
    _d.mkdir(parents=True, exist_ok=True)

VARIANT_NAMES = {"completo": "Completo", "a_priori": "A priori (sem TTL e porta)",
                 "estaveis": "Estáveis SHAP (limite superior)", "sem_TTL": "Sem TTL", "sem_porta": "Sem porta"}


# --------------------------------------------------------------------------- utilitários
def all_features() -> list[str]:
    return list(joblib.load(MODELS_DIR / "preprocessador.joblib").features_)


def explain_key() -> str:
    """Melhor modelo de árvores: maior F1 macro médio na validação dos dois domínios (Cenário A)."""
    rows = [r for r in te.load_results("A") if r["key"] in TREE_KEYS]
    mean = pd.DataFrame(rows).groupby("key")["f1_val"].mean()
    return mean.idxmax()


def scen(src: str, dst: str) -> str:
    return "A" if src == dst else ("B (combinado)" if src == "COMB" else "B")


def direction(src: str, dst: str) -> str:
    s = "Combinado" if src == "COMB" else DOMAIN_SHORT[src]
    return f"{s} → {DOMAIN_SHORT[dst]}"


def load_artifact(src: str, key: str) -> dict:
    return joblib.load(te.artifact_path(src, key, prefix="B" if src == "COMB" else "A"))


def load_train_val(src: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if src != "COMB":
        return te.load_split(src, "train"), te.load_split(src, "val")
    out = []
    for p in ("train", "val"):
        frames = []
        for d in TESTS:
            df = te.load_split(d, p)
            df[DOMAIN_COL] = d
            frames.append(df)
        out.append(pd.concat(frames, ignore_index=True))
    return out[0], out[1]


def balanced_sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Amostra com metade benigno, metade ataque (para descrever como o modelo separa as classes)."""
    parts = []
    for y in (0, 1):
        g = df[df[TARGET_BINARY] == y]
        parts.append(g.sample(n=min(n // 2, len(g)), random_state=seed))
    return pd.concat(parts)


def tree_shap(art: dict, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Valores SHAP exactos (TreeSHAP) na escala de saída do modelo (log-odds em XGB/LGBM, prob. na RF)."""
    e = shap.TreeExplainer(art["model"])
    v = e.shap_values(X)
    if isinstance(v, list):
        v = v[1]
    if v.ndim == 3:
        v = v[..., 1]
    return v, float(np.ravel(e.expected_value)[-1])


def pt_labels(fig) -> None:
    """Traduz os rótulos automáticos do shap ("Sum of N other features", "N other features")."""
    fig.canvas.draw()
    for ax in fig.axes:
        labels = [x.get_text() for x in ax.get_yticklabels()]
        if any("other features" in s for s in labels):
            ax.set_yticks(ax.get_yticks())
            ax.set_yticklabels([s.replace("Sum of ", "Soma de ").replace("other features", "outros atributos")
                                for s in labels])


def fmt_p(p: float) -> str:
    """p-valor para as tabelas; abaixo da precisão numérica (p = 0) escreve-se p < 10⁻³⁰⁰."""
    if np.isnan(p):
        return "—"
    return "p < 10⁻³⁰⁰" if p < 1e-300 else f"{p:.2e}"


def fmt_ci(m: dict, k: str, d: int = 4) -> str:
    lo, hi = m.get(f"{k}_lo"), m.get(f"{k}_hi")
    return f"{m[k]:.{d}f} [{lo:.{d}f}; {hi:.{d}f}]" if lo is not None else f"{m[k]:.{d}f}"


# --------------------------------------------------------------------------- 1–2. SHAP global e estabilidade
def global_shap() -> None:
    for key in TREE_KEYS:
        for dom in TESTS:
            f = EXP / f"global_{dom}_{key}.npz"
            if f.exists():
                continue
            art = load_artifact(dom, key)
            n = N_SHAP_RF if key == "RF" else N_SHAP
            sample = balanced_sample(te.load_split(dom, "test"), n)
            X = art["preprocessor"].transform(sample)
            t0 = time.perf_counter()
            v, base = tree_shap(art, X)
            np.savez_compressed(f, shap=v, X=X, base=base, idx=sample.index.to_numpy(),
                                y=sample[TARGET_BINARY].to_numpy())
            MON.log(f"SHAP global {dom}/{key}: {len(X)} fluxos em {time.perf_counter() - t0:.0f}s")


def importance(dom: str, key: str, kind: str = "global") -> pd.Series:
    z = np.load(EXP / f"{kind}_{dom}_{key}.npz")
    return pd.Series(np.abs(z["shap"]).mean(0), index=all_features())


def stability_table() -> pd.DataFrame:
    rows = []
    for key in TREE_KEYS:
        a, b = importance("UNSW", key), importance("CIC2018", key)
        top_a, top_b = set(a.nlargest(10).index), set(b.nlargest(10).index)
        rho, p = spearmanr(a, b)
        rows.append({"Modelo": MODEL_NAMES[key], "Fluxos explicados por domínio": N_SHAP_RF if key == "RF" else N_SHAP,
                     "Spearman (39 atributos)": rho, "p-valor": p, "Atributos comuns no top-10": len(top_a & top_b),
                     "Comuns": ", ".join(sorted(top_a & top_b))})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES_DIR / "shap_estabilidade.csv", index=False, encoding="utf-8")
    return tab


def importance_table(key: str) -> pd.DataFrame:
    a, b = importance("UNSW", key), importance("CIC2018", key)
    tab = pd.DataFrame({"Atributo": a.index, "|SHAP| médio UNSW": a.values, "|SHAP| médio CIC-2018": b.values})
    tab["Posição UNSW"] = tab["|SHAP| médio UNSW"].rank(ascending=False, method="first").astype(int)
    tab["Posição CIC-2018"] = tab["|SHAP| médio CIC-2018"].rank(ascending=False, method="first").astype(int)
    tab = tab.sort_values("Posição UNSW")
    tab.to_csv(TABLES_DIR / "shap_importancia.csv", index=False, encoding="utf-8")
    return tab


def beeswarm(dom: str, key: str) -> None:
    z = np.load(EXP / f"global_{dom}_{key}.npz")
    ex = shap.Explanation(values=z["shap"], base_values=np.full(len(z["shap"]), z["base"]), data=z["X"],
                          feature_names=all_features())
    plt.figure()
    shap.plots.beeswarm(ex, max_display=15, show=False, plot_size=(8, 6.5))
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_xlabel("Valor SHAP (contribuição para o log-odds de ataque)")
    ax.set_title(f"SHAP — {MODEL_NAMES[key]} treinado e explicado no {te.DOMAINS[dom]}\n"
                 f"({len(z['X']):,} fluxos de teste".replace(",", " ") + ": metade benignos, metade ataques)", fontsize=10)
    if len(fig.axes) > 1:
        cb = fig.axes[-1]
        cb.set_ylabel("Valor do atributo (após log1p)")
        cb.set_yticklabels(["Baixo", "Alto"])
    pt_labels(fig)
    fig.savefig(FIGURES_DIR / f"shap_beeswarm_{dom}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- 3. atributos estáveis
def select_stable(key: str) -> dict:
    f = EXP / "selecao_estaveis.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    ranks = {}
    for dom in TESTS:
        g = EXP / f"val_{dom}_{key}.npz"
        art = load_artifact(dom, key)
        if not g.exists():
            sample = balanced_sample(te.load_split(dom, "val"), N_SHAP)
            v, base = tree_shap(art, art["preprocessor"].transform(sample))
            np.savez_compressed(g, shap=v, base=base)
        ranks[dom] = importance(dom, key, kind="val").sort_values(ascending=False)
    train, val = load_train_val("COMB")
    params = load_artifact("COMB", key)["params"]
    trials = []
    for k in K_CANDIDATES:
        feats = [c for c in all_features() if c in set(ranks["UNSW"].index[:k]) & set(ranks["CIC2018"].index[:k])]
        art = fit_variant(key, feats, params, train, val, "COMB")
        trials.append({"k": k, "atributos": feats, "n": len(feats), "f1_val": art["f1_val"],
                       "threshold": art["threshold"]})
        MON.log(f"estáveis k={k}: {len(feats)} atributos, F1 val combinado={art['f1_val']:.4f}")
    best = max(trials, key=lambda t: (round(t["f1_val"], 6), -t["k"]))
    res = {"modelo": key, "trials": trials, "k": best["k"], "atributos": best["atributos"],
           "importancia_val": {d: ranks[d].to_dict() for d in TESTS}}
    f.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def save_stable_lists(sel: dict) -> pd.DataFrame:
    r_u = pd.Series(sel["importancia_val"]["UNSW"]).rank(ascending=False, method="first").astype(int)
    r_c = pd.Series(sel["importancia_val"]["CIC2018"]).rank(ascending=False, method="first").astype(int)
    tab = pd.DataFrame({"Atributo": sel["atributos"],
                        "Posição SHAP UNSW (validação)": [r_u[a] for a in sel["atributos"]],
                        "Posição SHAP CIC-2018 (validação)": [r_c[a] for a in sel["atributos"]]})
    tab.to_csv(TABLES_DIR / "atributos_estaveis.csv", index=False, encoding="utf-8")
    a_priori = [c for c in all_features() if c not in SPURIOUS["TTL"] + SPURIOUS["porta"]]
    (MODELS_DIR / "atributos_cenario_C.json").write_text(json.dumps({
        "estaveis_shap": {"atributos": sel["atributos"], "k": sel["k"], "modelo_selecao": sel["modelo"],
                          "nota": "Seleccionados com dados rotulados (validação) dos dois domínios: limite superior "
                                  "nos Cenários A/B; teste principal da H2 no Cenário C."},
        "estaveis_sem_ttl_porta": {"atributos": [c for c in sel["atributos"] if c not in SPURIOUS["TTL"] + SPURIOUS["porta"]],
                                   "nota": "Estáveis SHAP sem MIN_TTL, MAX_TTL e L4_DST_PORT (análise secundária do Cenário C)."},
        "a_priori": {"atributos": a_priori, "removidos": SPURIOUS["TTL"] + SPURIOUS["porta"]},
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    return tab


# --------------------------------------------------------------------------- 4. variantes
def variant_features(sel: dict) -> dict:
    feats = all_features()
    no = lambda drop: [c for c in feats if c not in drop]
    return {"a_priori": (no(SPURIOUS["TTL"] + SPURIOUS["porta"]), TREE_KEYS),
            "estaveis": (sel["atributos"], TREE_KEYS),
            "sem_TTL": (no(SPURIOUS["TTL"]), [sel["modelo"]]),
            "sem_porta": (no(SPURIOUS["porta"]), [sel["modelo"]])}


def fit_variant(key: str, feats: list, params: dict, train: pd.DataFrame, val: pd.DataFrame, src: str) -> dict:
    """Re-treina `key` com os hiperparâmetros da origem e só com `feats`; limiar na validação da origem."""
    pre = Preprocessor(features=feats).fit(train)
    y_tr = train[TARGET_BINARY].to_numpy()
    builder = te.model_specs(float((y_tr == 0).sum() / (y_tr == 1).sum()))[key][0]
    X = pre.transform(train)
    t0 = time.perf_counter()
    est = te.fit_model(key, builder(params), X, y_tr)
    del X
    thr, f1 = te.best_threshold(val[TARGET_BINARY].to_numpy(), te.raw_score(key, est, pre.transform(val)))
    return {"key": key, "domain": src, "preprocessor": pre, "model": est, "threshold": thr, "params": params,
            "f1_val": f1, "fit_seconds": time.perf_counter() - t0}


def record(variant: str, key: str, src: str, dst: str, s: np.ndarray, thr: float, n_feats: int, test: pd.DataFrame):
    name = f"V_{variant}_{src}_to_{dst}_{key}"
    np.save(EXP / f"{name}_scores.npy", s.astype(np.float32))
    m = te.evaluate_ext(test[TARGET_BINARY].to_numpy(), s, thr)
    row = {"variant": variant, "key": key, "src": src, "dst": dst, "threshold": thr, "n_features": n_feats,
           "metrics": m, "family_recall": te.family_recall(test, s, thr).to_dict()}
    (EXP / f"{name}.json").write_text(json.dumps(row, default=str, indent=1), encoding="utf-8")
    MON.log(f"{VARIANT_NAMES[variant]} {direction(src, dst)} {key}: F1={m['f1_macro']:.4f} FPR={m['fpr']:.5f} "
            f"recall={m['recall']:.4f}")


def run_variants(sel: dict) -> None:
    tests = {d: te.load_split(d, "test") for d in TESTS}
    feats_all = all_features()
    # configuração completa: reutiliza as pontuações dos Cenários A e B
    for key in TREE_KEYS:
        for src in SOURCES:
            for dst in TESTS:
                if (EXP / f"V_completo_{src}_to_{dst}_{key}.json").exists():
                    continue
                if src == dst:
                    s = np.load(te.CACHE_DIR / f"A_{src}_{key}_scores.npy")
                else:
                    s = np.load(te.CACHE_DIR / f"B_{src}_to_{dst}_{key}_scores.npy")
                record("completo", key, src, dst, s, load_artifact(src, key)["threshold"], len(feats_all), tests[dst])
    for variant, (feats, keys) in variant_features(sel).items():
        for key in keys:
            for src in SOURCES:
                path = MODELS_DIR / f"V_{variant}_{src}_{key}.joblib"
                if all((EXP / f"V_{variant}_{src}_to_{d}_{key}.json").exists() for d in TESTS):
                    continue
                if path.exists():
                    art = joblib.load(path)
                else:
                    MON.log(f"{VARIANT_NAMES[variant]}: treino {src}/{key} com {len(feats)} atributos")
                    train, val = load_train_val(src)
                    art = fit_variant(key, feats, load_artifact(src, key)["params"], train, val, src)
                    del train, val
                    joblib.dump(art, path)
                for dst in TESTS:
                    record(variant, key, src, dst, te.score(art, tests[dst]), art["threshold"], len(feats), tests[dst])


def load_variants() -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in EXP.glob("V_*.json")]


def mcnemar_vs_full(variant: str, key: str, src: str, dst: str, y: np.ndarray) -> float:
    rv = json.loads((EXP / f"V_{variant}_{src}_to_{dst}_{key}.json").read_text(encoding="utf-8"))
    rf = json.loads((EXP / f"V_completo_{src}_to_{dst}_{key}.json").read_text(encoding="utf-8"))
    cv = (np.load(EXP / f"V_{variant}_{src}_to_{dst}_{key}_scores.npy") >= rv["threshold"]) == y
    cf = (np.load(EXP / f"V_completo_{src}_to_{dst}_{key}_scores.npy") >= rf["threshold"]) == y
    b, c = int(np.sum(cf & ~cv)), int(np.sum(~cf & cv))
    tab = [[int(np.sum(cf & cv)), b], [c, int(np.sum(~cf & ~cv))]]
    return float(mcnemar(tab, exact=(b + c) < 25, correction=True).pvalue)


def variants_table() -> pd.DataFrame:
    ys = {d: te.load_split(d, "test")[TARGET_BINARY].to_numpy() for d in TESTS}
    out = []
    for r in load_variants():
        m = r["metrics"]
        full = json.loads((EXP / f"V_completo_{r['src']}_to_{r['dst']}_{r['key']}.json").read_text(encoding="utf-8"))
        out.append({
            "Cenario": scen(r["src"], r["dst"]), "Direccao": direction(r["src"], r["dst"]),
            "Modelo": MODEL_NAMES[r["key"]], "Configuracao": VARIANT_NAMES[r["variant"]],
            "Atributos": r["n_features"],
            "F1 macro": m["f1_macro"], "F1 IC inf": m["f1_macro_lo"], "F1 IC sup": m["f1_macro_hi"],
            "FPR benigno destino": m["fpr"], "FPR IC inf": m["fpr_lo"], "FPR IC sup": m["fpr_hi"],
            "Recall": m["recall"], "Recall IC inf": m["recall_lo"], "Recall IC sup": m["recall_hi"],
            "PR-AUC": m["pr_auc"], "PR-AUC IC inf": m.get("pr_auc_lo"), "PR-AUC IC sup": m.get("pr_auc_hi"),
            "MCC": m["mcc"], "Delta F1 vs completo (pp)": 100 * (m["f1_macro"] - full["metrics"]["f1_macro"]),
            "McNemar p (vs completo)": np.nan if r["variant"] == "completo"
            else mcnemar_vs_full(r["variant"], r["key"], r["src"], r["dst"], ys[r["dst"]]),
            "_o": (["A", "B", "B (combinado)"].index(scen(r["src"], r["dst"])), r["src"], r["dst"],
                   TREE_KEYS.index(r["key"]), list(VARIANT_NAMES).index(r["variant"])),
        })
    tab = pd.DataFrame(out).sort_values("_o").drop(columns="_o").reset_index(drop=True)
    tab.to_csv(TABLES_DIR / "atributos_estaveis_vs_completo.csv", index=False, encoding="utf-8")
    return tab


# --------------------------------------------------------------------------- 5. falsos negativos no Cenário B
def fn_shap(key: str) -> pd.DataFrame:
    rows = []
    for variant in ("completo", "a_priori"):
        for src, dst in (("UNSW", "CIC2018"), ("CIC2018", "UNSW")):
            f = EXP / f"fn_{variant}_{src}_to_{dst}.npz"
            art = load_artifact(src, key) if variant == "completo" else joblib.load(MODELS_DIR / f"V_{variant}_{src}_{key}.joblib")
            feats = art["preprocessor"].features_
            if not f.exists():
                test = te.load_split(dst, "test")
                s = np.load(EXP / f"V_{variant}_{src}_to_{dst}_{key}_scores.npy")
                fn = (test[TARGET_BINARY].to_numpy() == 1) & (s < art["threshold"])
                sample = test[fn].sample(n=min(N_SHAP, int(fn.sum())), random_state=SEED)
                X = art["preprocessor"].transform(sample)
                v, base = tree_shap(art, X)
                np.savez_compressed(f, shap=v, X=X, base=base, n_fn=int(fn.sum()),
                                    fam=sample[TARGET_FAMILY].astype(str).to_numpy())
            z = np.load(f)
            v = z["shap"]
            neg = np.minimum(v, 0)
            mean_neg = pd.Series(neg.mean(0), index=feats).sort_values()
            top_neg = np.array(feats)[np.argmin(v, axis=1)]
            spur = [c for c in SPURIOUS["TTL"] + SPURIOUS["porta"] if c in feats]
            ttl = [c for c in SPURIOUS["TTL"] if c in feats]
            share = lambda cols: float(-neg[:, [feats.index(c) for c in cols]].sum() / -neg.sum()) if cols else 0.0
            top3 = np.argsort(v, axis=1)[:, :3]
            rows.append({
                "Configuracao": VARIANT_NAMES[variant], "Direccao": direction(src, dst), "variant": variant,
                "src": src, "dst": dst, "Falsos negativos": int(z["n_fn"]), "Explicados": len(v),
                "% FN em que o atributo mais 'benigno' é TTL": 100 * float(np.isin(top_neg, SPURIOUS["TTL"]).mean()),
                "% FN em que o atributo mais 'benigno' é a porta": 100 * float(np.isin(top_neg, SPURIOUS["porta"]).mean()),
                "% FN com TTL/porta no top-3 'benigno'": 100 * float(np.isin(np.array(feats)[top3], spur).any(1).mean()) if spur else 0.0,
                "% da contribuição negativa total devida ao TTL": 100 * share(ttl),
                "% da contribuição negativa total devida à porta": 100 * share([c for c in SPURIOUS["porta"] if c in feats]),
                "Top-5 atributos que empurram para benigno": ", ".join(mean_neg.index[:5]),
                "_mean_neg": mean_neg.to_dict(),
            })
    tab = pd.DataFrame(rows)
    tab.drop(columns=["_mean_neg", "variant", "src", "dst"]).to_csv(TABLES_DIR / "shap_falsos_negativos_cenario_B.csv",
                                                                   index=False, encoding="utf-8")
    plot_fn(tab, key)
    return tab


def plot_fn(tab: pd.DataFrame, key: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (_, r) in zip(axes.ravel(), tab.iterrows()):
        s = pd.Series(r["_mean_neg"]).sort_values().head(12)[::-1]
        colors = ["#C44E52" if c in SPURIOUS["TTL"] + SPURIOUS["porta"] else "#4C72B0" for c in s.index]
        ax.barh(s.index, -s.values, color=colors)
        ax.set_title(f"{r['Direccao']} — {r['Configuracao']}\n{r['Falsos negativos']:,} ataques não detectados "
                     f"({r['Explicados']:,} explicados)".replace(",", " "), fontsize=10)
        ax.set_xlabel("Contribuição média para 'benigno' (−SHAP, log-odds)")
        ax.tick_params(axis="y", labelsize=8.5)
    fig.suptitle(f"Falsos negativos no Cenário B ({MODEL_NAMES[key]}): atributos que mais empurram para 'benigno'\n"
                 "(a vermelho: TTL e porta de destino)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_falsos_negativos_cenario_B.png", dpi=200)
    plt.close(fig)
    for src, dst in (("UNSW", "CIC2018"), ("CIC2018", "UNSW")):
        z = np.load(EXP / f"fn_completo_{src}_to_{dst}.npz")
        ex = shap.Explanation(values=z["shap"], base_values=np.full(len(z["shap"]), z["base"]), data=z["X"],
                              feature_names=all_features())
        plt.figure()
        shap.plots.beeswarm(ex, max_display=12, show=False, plot_size=(8, 6))
        f = plt.gcf()
        f.axes[0].set_xlabel("Valor SHAP (contribuição para o log-odds de ataque)")
        f.axes[0].set_title(f"Falsos negativos {direction(src, dst)} — {MODEL_NAMES[key]} (atributos completos)", fontsize=10)
        if len(f.axes) > 1:
            f.axes[-1].set_ylabel("Valor do atributo (após log1p)")
            f.axes[-1].set_yticklabels(["Baixo", "Alto"])
        pt_labels(f)
        f.savefig(FIGURES_DIR / f"shap_beeswarm_FN_{src}_para_{dst}.png", dpi=200, bbox_inches="tight")
        plt.close(f)


# --------------------------------------------------------------------------- 6. fidelidade
def fidelity(key: str) -> pd.DataFrame:
    f = TABLES_DIR / "fidelidade.csv"
    if f.exists():
        return pd.read_csv(f)
    rows = []
    rng = np.random.default_rng(SEED)
    feats = all_features()
    for dom in TESTS:
        art = load_artifact(dom, key)
        pre, model = art["preprocessor"], art["model"]
        train = te.load_split(dom, "train")
        ben = train[train[TARGET_BINARY] == 0]
        med = np.median(pre.transform(ben.sample(n=min(200_000, len(ben)), random_state=SEED)), axis=0)
        del ben
        del train
        test = te.load_split(dom, "test")
        s = np.load(te.CACHE_DIR / f"A_{dom}_{key}_scores.npy")
        tp = test[(test[TARGET_BINARY].to_numpy() == 1) & (s >= art["threshold"])]
        tp = tp.sample(n=min(N_FIDELITY, len(tp)), random_state=SEED)
        X = pre.transform(tp)
        v, _ = tree_shap(art, X)
        order_shap = np.argsort(-np.abs(v), axis=1)
        proba = lambda A: model.predict_proba(A)[:, 1]

        def curve(order):
            out = []
            for k in range(len(feats) + 1):
                A = X.copy()
                if k:
                    rows_i = np.repeat(np.arange(len(A)), k)
                    cols_i = order[:, :k].ravel()
                    A[rows_i, cols_i] = med[cols_i]
                out.append(proba(A).mean())
            return np.array(out)

        c_shap = curve(order_shap)
        c_rand = np.array([curve(np.array([rng.permutation(len(feats)) for _ in range(len(X))]))
                           for _ in range(N_RANDOM_ORDERS)])
        for k in range(len(feats) + 1):
            rows.append({"Dominio": DOMAIN_SHORT[dom], "Atributos substituidos": k,
                         "Prob. media (ordem SHAP)": c_shap[k], "Prob. media (ordem aleatoria)": c_rand[:, k].mean(),
                         "DP entre ordens aleatorias": c_rand[:, k].std()})
        MON.log(f"fidelidade {dom}: prob. inicial {c_shap[0]:.3f}; após 5 atributos SHAP {c_shap[5]:.3f} "
                f"vs aleatório {c_rand[:, 5].mean():.3f}")
    tab = pd.DataFrame(rows)
    tab.to_csv(f, index=False, encoding="utf-8")
    return tab


def plot_fidelity(tab: pd.DataFrame, key: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, dom in zip(axes, TESTS):
        t = tab[tab["Dominio"] == DOMAIN_SHORT[dom]]
        k = t["Atributos substituidos"]
        ax.plot(k, t["Prob. media (ordem SHAP)"], marker="o", ms=3, label="Ordem por |SHAP| (maior primeiro)")
        ax.plot(k, t["Prob. media (ordem aleatoria)"], marker="s", ms=3, label=f"Ordem aleatória (média de {N_RANDOM_ORDERS})")
        ax.fill_between(k, t["Prob. media (ordem aleatoria)"] - t["DP entre ordens aleatorias"],
                        t["Prob. media (ordem aleatoria)"] + t["DP entre ordens aleatorias"], alpha=0.2, color="C1")
        ax.set_title(f"{te.DOMAINS[dom]} — {MODEL_NAMES[key]}", fontsize=11)
        ax.set_xlabel("Atributos substituídos pela mediana benigna")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"Probabilidade média de ataque ({N_FIDELITY} verdadeiros positivos)")
    axes[0].legend(fontsize=9)
    fig.suptitle("Fidelidade das explicações SHAP", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fidelidade.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- 7. explicações locais + LIME
def local_explanations(key: str) -> pd.DataFrame:
    f = TABLES_DIR / "lime_vs_shap.csv"
    if f.exists():
        return pd.read_csv(f)
    feats = all_features()
    rows = []
    for dom in TESTS:
        art = load_artifact(dom, key)
        pre, model = art["preprocessor"], art["model"]
        test = te.load_split(dom, "test")
        y = test[TARGET_BINARY].to_numpy()
        pred = np.load(te.CACHE_DIR / f"A_{dom}_{key}_scores.npy") >= art["threshold"]
        fam = test[TARGET_FAMILY].astype(str).to_numpy()
        cases = []
        for fa in FAMILIES:
            ok = (fam == fa) & (pred == (fa != "Benigno"))
            if ok.any():
                cases.append((fa, "correcto", np.random.default_rng(SEED).choice(np.flatnonzero(ok))))
        fp = (y == 0) & pred
        if fp.any():
            cases.append(("Benigno", "falso positivo", np.random.default_rng(SEED).choice(np.flatnonzero(fp))))
        train = te.load_split(dom, "train")
        train = train.sample(n=min(20_000, len(train)), random_state=SEED)
        lime_exp = LimeTabularExplainer(pre.transform(train), feature_names=feats, class_names=["Benigno", "Ataque"],
                                        discretize_continuous=True, random_state=SEED)
        e = shap.TreeExplainer(model)
        for fa, kind, i in cases:
            row = test.iloc[[i]]
            x = pre.transform(row)
            v = e.shap_values(x)
            v = (v[1] if isinstance(v, list) else v).reshape(-1)
            base = float(np.ravel(e.expected_value)[-1])
            p = float(model.predict_proba(x)[0, 1])
            ex = shap.Explanation(values=v, base_values=base, data=row[feats].to_numpy(dtype=float)[0],
                                  feature_names=feats)
            plt.figure()
            shap.plots.waterfall(ex, max_display=10, show=False)
            fig = plt.gcf()
            pt_labels(fig)
            tag = "FP" if kind == "falso positivo" else fa
            fig.suptitle(f"{te.DOMAINS[dom]} — {fa} ({kind}), P(ataque) = {p:.3f}\n"
                         f"Attack: {row['Attack'].astype(str).iloc[0]}; valores em unidades originais; "
                         "contribuições em log-odds", fontsize=9.5, y=1.02)
            fname = f"{dom}_{tag.replace(' ', '_')}.png"
            fig.savefig(WF_DIR / fname, dpi=200, bbox_inches="tight")
            plt.close(fig)
            le = lime_exp.explain_instance(x[0], model.predict_proba, num_features=5, num_samples=5000)
            lime_top = [feats[j] for j, _ in le.as_map()[1]]
            shap_top = [feats[j] for j in np.argsort(-np.abs(v))[:5]]
            if dom == "UNSW" and fa == "Negação de serviço":
                lf = le.as_pyplot_figure(label=1)
                lf.axes[0].set_title(f"LIME — {te.DOMAINS[dom]}, {fa} (5 atributos)", fontsize=10)
                lf.savefig(FIGURES_DIR / "lime_exemplo.png", dpi=200, bbox_inches="tight")
                plt.close(lf)
            rows.append({"Dominio": DOMAIN_SHORT[dom], "Exemplo": f"{fa} ({kind})",
                         "Attack": row["Attack"].astype(str).iloc[0], "P(ataque)": p,
                         "Top-5 SHAP": ", ".join(shap_top), "Top-5 LIME": ", ".join(lime_top),
                         "Em comum": len(set(shap_top) & set(lime_top)), "Figura": f"waterfall/{fname}"})
        MON.log(f"explicações locais {dom}: {len(cases)} exemplos")
    tab = pd.DataFrame(rows)
    tab.to_csv(f, index=False, encoding="utf-8")
    return tab


# --------------------------------------------------------------------------- resumo
def ablation_table(vt: pd.DataFrame, key: str) -> pd.DataFrame:
    t = vt[(vt["Modelo"] == MODEL_NAMES[key]) &
           vt["Configuracao"].isin([VARIANT_NAMES[v] for v in ("completo", "sem_TTL", "sem_porta", "a_priori")])]
    piv = t.pivot_table(index="Configuracao", columns="Direccao", values="F1 macro", sort=False)
    cols = ["UNSW → UNSW", "CIC-2018 → CIC-2018", "UNSW → CIC-2018", "CIC-2018 → UNSW",
            "Combinado → UNSW", "Combinado → CIC-2018"]
    piv = piv[[c for c in cols if c in piv.columns]]
    full = piv.loc[VARIANT_NAMES["completo"]]
    out = piv.copy()
    for c in piv.columns:
        out[c] = [f"{v:.4f} ({100 * (v - full[c]):+.2f} pp)" if n != VARIANT_NAMES["completo"] else f"{v:.4f}"
                  for n, v in piv[c].items()]
    out = out.reset_index().rename(columns={"Configuracao": "Configuração"})
    piv.reset_index().to_csv(TABLES_DIR / "ablacao.csv", index=False, encoding="utf-8")
    return out


def compare_md(vt: pd.DataFrame, scenarios: list[str], variants: list[str]) -> str:
    t = vt[vt["Cenario"].isin(scenarios) & vt["Configuracao"].isin([VARIANT_NAMES[v] for v in variants])]
    ci = lambda r, k, a, b, d=4: f"{r[k]:.{d}f} [{r[a]:.{d}f}; {r[b]:.{d}f}]"
    rows = [{"Direcção": r["Direccao"], "Modelo": r["Modelo"], "Configuração": r["Configuracao"], "N.º atr.": r["Atributos"],
             "F1 macro [IC 95%]": ci(r, "F1 macro", "F1 IC inf", "F1 IC sup"),
             "FPR benigno destino [IC 95%]": ci(r, "FPR benigno destino", "FPR IC inf", "FPR IC sup", 5),
             "Recall [IC 95%]": ci(r, "Recall", "Recall IC inf", "Recall IC sup"),
             "PR-AUC [IC 95%]": ci(r, "PR-AUC", "PR-AUC IC inf", "PR-AUC IC sup"),
             "Δ F1 vs completo (pp)": "—" if r["Configuracao"] == VARIANT_NAMES["completo"] else f"{r['Delta F1 vs completo (pp)']:+.2f}",
             "McNemar p": fmt_p(r["McNemar p (vs completo)"])}
            for _, r in t.iterrows()]
    return df_to_markdown(pd.DataFrame(rows))


def write_summary(key: str, sel: dict) -> None:
    imp = importance_table(key)
    stab = stability_table()
    stable_tab = save_stable_lists(sel)
    vt = variants_table()
    fn = fn_shap(key)
    fid = fidelity(key)
    plot_fidelity(fid, key)
    loc = local_explanations(key)

    top = pd.DataFrame({"Posição": range(1, 11),
                        "UNSW": imp.nsmallest(10, "Posição UNSW")["Atributo"].tolist(),
                        "|SHAP| UNSW": imp.nsmallest(10, "Posição UNSW")["|SHAP| médio UNSW"].round(4).tolist(),
                        "CIC-2018": imp.nsmallest(10, "Posição CIC-2018")["Atributo"].tolist(),
                        "|SHAP| CIC-2018": imp.nsmallest(10, "Posição CIC-2018")["|SHAP| médio CIC-2018"].round(4).tolist()})
    k_tab = pd.DataFrame([{"k": t["k"], "Atributos no top-k dos dois domínios": t["n"],
                           "F1 macro (validação combinada)": round(t["f1_val"], 4),
                           "Escolhido": "sim" if t["k"] == sel["k"] else ""} for t in sel["trials"]])
    fid_s = fid[fid["Atributos substituidos"].isin([0, 1, 3, 5, 10])].copy()
    fid_s["Queda (ordem SHAP)"] = fid_s["Prob. media (ordem SHAP)"] - fid_s.groupby("Dominio")["Prob. media (ordem SHAP)"].transform("first")
    fid_s["Queda (ordem aleatória)"] = fid_s["Prob. media (ordem aleatoria)"] - fid_s.groupby("Dominio")["Prob. media (ordem aleatoria)"].transform("first")
    fid_s = fid_s[["Dominio", "Atributos substituidos", "Prob. media (ordem SHAP)", "Prob. media (ordem aleatoria)",
                   "Queda (ordem SHAP)", "Queda (ordem aleatória)"]]
    fid_s.columns = ["Domínio", "Atributos substituídos", "P média (ordem SHAP)", "P média (ordem aleatória)",
                     "Queda (SHAP)", "Queda (aleatória)"]
    fn_md = fn.drop(columns=["_mean_neg", "variant", "src", "dst"]).rename(columns={"Configuracao": "Configuração",
                                                                                    "Direccao": "Direcção"})
    notes = NOTES_DIR / "explicabilidade.md"
    obs = notes.read_text(encoding="utf-8").strip() if notes.exists() else "_(por preencher)_"

    body = f"""
Modelo explicado: **{MODEL_NAMES[key]}** — entre RF, XGBoost e LightGBM, o de maior F1 macro médio na validação dos dois domínios (Cenário A). SHAP = TreeSHAP exacto, na escala log-odds de ataque, sobre os atributos pré-processados (log1p nos volumes). As amostras explicadas têm metade de fluxos benignos e metade de ataques.

### 5.4.1 Explicações globais — 10 atributos mais importantes (|SHAP| médio, {N_SHAP:,} fluxos de teste por domínio)

{df_to_markdown(top)}

Figuras: results/figures/shap_beeswarm_UNSW.png e shap_beeswarm_CIC2018.png. Tabela completa: results/tables/shap_importancia.csv.

### 5.4.2 Estabilidade das importâncias entre domínios

Modelos treinados separadamente no UNSW e no CIC-2018, cada um explicado no teste do seu domínio. Spearman entre as ordenações dos 39 atributos por |SHAP| médio.

{df_to_markdown(stab, "{:.4f}")}

### 5.4.3 Atributos estáveis

Selecção: importância SHAP do {MODEL_NAMES[key]} calculada na **validação** de cada domínio ({N_SHAP:,} fluxos por domínio; o teste nunca foi usado); conjunto = atributos no top-k dos dois domínios; k escolhido pelo F1 macro na validação combinada (modelo re-treinado no treino combinado com os hiperparâmetros do Cenário B).

{df_to_markdown(k_tab)}

**Lista final (k = {sel["k"]}, {len(sel["atributos"])} atributos):** {", ".join(sel["atributos"])}. Guardada em results/tables/atributos_estaveis.csv e em models/atributos_cenario_C.json (juntamente com a variante a priori), para o Cenário C.

**Limite superior:** a selecção usou dados rotulados (validação) dos dois domínios. Os resultados dos atributos estáveis no Cenário B são por isso um **limite superior** do que esta abordagem conseguiria num domínio realmente novo; o teste principal da Hipótese H2 é o Cenário C (tráfego real).

### Comparação de configurações de atributos — Cenário B

Três configurações: **completo** (39 atributos); **a priori** (sem MIN_TTL, MAX_TTL e L4_DST_PORT, decidido sem dados do destino — a avaliação honesta da remoção de atributos espúrios); **estáveis SHAP** (limite superior). Cada variante foi re-treinada com os hiperparâmetros da configuração completa e o limiar fixado na validação da origem; nada é reajustado no destino. IC 95% por bootstrap ({te.BOOTSTRAP:,} reamostragens; PR-AUC com bootstrap de Poisson). McNemar compara as previsões emparelhadas com as da configuração completa no mesmo teste.

{compare_md(vt, ["B"], ["completo", "a_priori", "estaveis"])}

Treino combinado (mesmas configurações):

{compare_md(vt, ["B (combinado)"], ["completo", "a_priori", "estaveis"])}

### Mesmas configurações no Cenário A

{compare_md(vt, ["A"], ["completo", "a_priori", "estaveis"])}

Tabela completa (todas as variantes, IC e McNemar): results/tables/atributos_estaveis_vs_completo.csv.

### Falsos negativos no Cenário B — o que empurra os ataques para "benigno"

SHAP dos modelos da origem ({MODEL_NAMES[key]}) sobre ataques do teste de destino que não foram detectados (até {N_SHAP:,} por direcção). "Atributo mais benigno" = o de SHAP mais negativo nesse fluxo.

{df_to_markdown(fn_md, "{:.2f}")}

Figuras: results/figures/shap_falsos_negativos_cenario_B.png (TTL e porta a vermelho) e shap_beeswarm_FN_*.png.

### 5.4.4 Fidelidade

{N_FIDELITY} verdadeiros positivos por domínio ({MODEL_NAMES[key]}, Cenário A); os atributos são substituídos, um a um, pelo valor mediano do tráfego benigno do treino, por ordem de |SHAP| (maior primeiro) ou por ordem aleatória ({N_RANDOM_ORDERS} repetições).

{df_to_markdown(fid_s, "{:.4f}")}

Figura: results/figures/fidelidade.png. Curva completa: results/tables/fidelidade.csv.

### Explicações locais e comparação com LIME

Um exemplo correctamente classificado por família harmonizada e um falso positivo por domínio (gráficos waterfall em results/figures/waterfall/). Para cada exemplo, os 5 atributos principais de SHAP (|valor|) e de LIME (5 000 amostras, atributos discretizados); exemplo de figura LIME: results/figures/lime_exemplo.png.

{df_to_markdown(loc.drop(columns=["Figura"]), "{:.4f}")}

### Ablação de atributos potencialmente espúrios ({MODEL_NAMES[key]}, F1 macro; entre parênteses, diferença para a configuração completa)

{df_to_markdown(ablation_table(vt, key))}

### Observações

{obs}
"""
    update_summary_section("Explicabilidade", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    key = explain_key()
    MON.log(f"Modelo explicado: {key}")
    if not args.summary_only:
        global_shap()
        for dom in TESTS:
            beeswarm(dom, key)
    sel = select_stable(key)
    MON.log(f"Atributos estáveis (k={sel['k']}): {sel['atributos']}")
    if not args.summary_only:
        run_variants(sel)
    write_summary(key, sel)
    MON.log(f"Concluído. Tempo total {MON.elapsed() / 60:.1f} min; pico de memória {MON.peak_gb():.2f} GB")


if __name__ == "__main__":
    main()
