"""Cenário B — avaliação entre conjuntos de dados (secção 5.3.2).

1. UNSW → CIC-2018 e CIC-2018 → UNSW: os modelos do Cenário A são aplicados ao teste do outro domínio
   com o pré-processador, os hiperparâmetros e o limiar do domínio de ORIGEM (nenhum reajuste no destino).
2. Treino combinado: procura aleatória numa amostra de 300 000 fluxos (estratificada por domínio e
   Attack), re-treino no treino combinado completo, limiar na validação combinada; avaliação em cada teste.

Uso:  python src/scenario_b.py            (tudo; resultados em cache são reaproveitados)
      python src/scenario_b.py --summary-only
"""
import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import train_eval as te
from config import FAMILIES, FIGURES_DIR, MODELS_DIR, TABLES_DIR, TARGET_BINARY
from train_eval import CACHE_DIR, DOMAIN_COL, DOMAIN_SHORT, MODEL_NAMES, MON, NOTES_DIR
from utils import df_to_markdown, update_summary_section

B_MODELS = ["LR", "RF", "XGB", "LGBM"]
DIRECTIONS = [("UNSW", "CIC2018"), ("CIC2018", "UNSW")]
TTL_COLS = ["MIN_TTL", "MAX_TTL"]


def label(src: str, dst: str) -> str:
    if src == "COMB":
        return f"Combinado → {DOMAIN_SHORT[dst]}"
    return f"{DOMAIN_SHORT[src]} → {DOMAIN_SHORT[dst]}"


def families_present(domain: str) -> set:
    return set(te.load_split(domain, "train")["Familia"].astype(str).unique())


# --------------------------------------------------------------------------- avaliação
def evaluate_on(art: dict, src: str, dst: str, test: pd.DataFrame, seen: set, cache_name: str) -> dict:
    y = test[TARGET_BINARY].to_numpy()
    s = te.score(art, test)
    np.save(CACHE_DIR / f"{cache_name}_scores.npy", s.astype(np.float32))
    m = te.evaluate(y, s, art["threshold"])
    fam = te.family_recall(test, s, art["threshold"]).to_dict()
    row = {"src": src, "dst": dst, "key": art["key"], "threshold": art["threshold"], "params": art["params"],
           "metrics": m, "family_recall": fam,
           "family_seen": {f: (f in seen) for f in fam}, "n_benign": int((y == 0).sum())}
    (CACHE_DIR / f"{cache_name}.json").write_text(json.dumps(row, default=str, indent=1), encoding="utf-8")
    MON.log(f"{label(src, dst)} {art['key']}: F1 macro={m['f1_macro']:.4f} FPR={m['fpr']:.5f} "
            f"recall={m['recall']:.4f}")
    return row


def run_cross() -> None:
    for src, dst in DIRECTIONS:
        test = te.load_split(dst, "test")
        seen = families_present(src)
        for key in B_MODELS:
            name = f"B_{src}_to_{dst}_{key}"
            if (CACHE_DIR / f"{name}.json").exists():
                continue
            art = joblib.load(te.artifact_path(src, key))  # pré-processador, hiperparâmetros e limiar da origem
            evaluate_on(art, src, dst, test, seen, name)


def run_combined() -> None:
    pre = joblib.load(MODELS_DIR / "preprocessador.joblib")
    parts = {}
    for p in ("train", "val"):
        frames = []
        for d in te.DOMAINS:
            df = te.load_split(d, p)
            df[DOMAIN_COL] = d
            frames.append(df)
        parts[p] = pd.concat(frames, ignore_index=True)
        del frames
    seen = set(parts["train"]["Familia"].astype(str).unique())
    for key in B_MODELS:
        if all((CACHE_DIR / f"B_COMB_to_{d}_{key}.json").exists() for d in te.DOMAINS):
            continue
        MON.log(f"Combinado/{key}: procura aleatória")
        art = te.tune_and_fit("COMB", key, pre, parts["train"], parts["val"])
        joblib.dump(art, te.artifact_path("COMB", key, prefix="B"))
        for d in te.DOMAINS:
            evaluate_on(art, "COMB", d, te.load_split(d, "test"), seen, f"B_COMB_to_{d}_{key}")


# --------------------------------------------------------------------------- desvio do TTL
TTL_GROUPS = {"unseen": ("TTL com valor já visto na origem", "TTL com valor nunca visto na origem"),
              "p": ("TTL dentro de [P1; P99] da origem", "TTL fora de [P1; P99] da origem")}


def ttl_shift() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benignos do teste de destino com TTL fora do observado no benigno de treino da origem.

    Três critérios: intervalo [mín; máx], intervalo robusto [P1; P99] e valor exacto nunca visto.
    Devolve a contagem por direcção e a FPR dos modelos da origem em cada grupo.
    """
    rows, fpr_rows = [], []
    for src, dst in DIRECTIONS:
        sb = te.load_split(src, "train")
        sb = sb[sb[TARGET_BINARY] == 0]
        db_all = te.load_split(dst, "test")
        ben = db_all[TARGET_BINARY].to_numpy() == 0
        db = db_all[ben]
        flags = {k: np.zeros(len(db), dtype=bool) for k in ("minmax", "p", "unseen")}
        row = {"Direcção": label(src, dst), "Benignos no teste de destino": len(db)}
        for c in TTL_COLS:
            lo, hi = sb[c].min(), sb[c].max()
            p1, p99 = sb[c].quantile([0.01, 0.99])
            out = ((db[c] < lo) | (db[c] > hi)).to_numpy()
            out_p = ((db[c] < p1) | (db[c] > p99)).to_numpy()
            unseen = ~db[c].isin(set(sb[c].unique())).to_numpy()
            flags["minmax"] |= out; flags["p"] |= out_p; flags["unseen"] |= unseen
            row[f"{c} origem [mín; máx]"] = f"[{lo:g}; {hi:g}]"
            row[f"{c} fora [mín; máx]"] = int(out.sum())
            row[f"{c} origem [P1; P99]"] = f"[{p1:g}; {p99:g}]"
            row[f"{c} fora [P1; P99]"] = int(out_p.sum())
            row[f"{c} valor nunca visto"] = int(unseen.sum())
        row["MIN ou MAX fora [mín; máx]"] = int(flags["minmax"].sum())
        row["MIN ou MAX fora [P1; P99]"] = int(flags["p"].sum())
        row["% fora [P1; P99]"] = round(100 * flags["p"].mean(), 2)
        row["MIN ou MAX com valor nunca visto"] = int(flags["unseen"].sum())
        row["% com valor nunca visto"] = round(100 * flags["unseen"].mean(), 2)
        rows.append(row)
        # FPR dos modelos da origem em cada grupo de fluxos benignos
        for key in B_MODELS:
            s = np.load(CACHE_DIR / f"B_{src}_to_{dst}_{key}_scores.npy")[ben]
            thr = json.loads((CACHE_DIR / f"B_{src}_to_{dst}_{key}.json").read_text(encoding="utf-8"))["threshold"]
            fp = s >= thr
            fr = {"Direcção": label(src, dst), "Modelo": MODEL_NAMES[key]}
            for g, (name_in, name_out) in TTL_GROUPS.items():
                f = flags[g]
                fr[f"FPR — {name_in}"] = float(fp[~f].mean()) if (~f).any() else np.nan
                fr[f"FPR — {name_out}"] = float(fp[f].mean()) if f.any() else np.nan
            fpr_rows.append(fr)
    tab, fpr = pd.DataFrame(rows), pd.DataFrame(fpr_rows)
    tab.to_csv(TABLES_DIR / "cenario_B_ttl.csv", index=False, encoding="utf-8")
    fpr.to_csv(TABLES_DIR / "cenario_B_ttl_fpr.csv", index=False, encoding="utf-8")
    return tab, fpr


# --------------------------------------------------------------------------- tabelas, figura, resumo
ORDER = DIRECTIONS + [("COMB", "UNSW"), ("COMB", "CIC2018")]


def load_b() -> list[dict]:
    """Resultados do Cenário B ordenados por direcção e modelo."""
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in CACHE_DIR.glob("B_*.json")]
    return sorted(rows, key=lambda r: (ORDER.index((r["src"], r["dst"])), B_MODELS.index(r["key"])))


def a_f1() -> dict:
    return {(r["domain"], r["key"]): r["test"]["f1_macro"] for r in te.load_results("A")}


def b_table(rows: list[dict]) -> pd.DataFrame:
    a = a_f1()
    out = []
    for r in rows:
        m = r["metrics"]
        f1_a_dst = a.get((r["dst"], r["key"]), np.nan)
        f1_a_src = a.get((r["src"], r["key"]), np.nan)
        out.append({
            "Direccao": label(r["src"], r["dst"]), "Modelo": MODEL_NAMES[r["key"]], "key": r["key"],
            "Origem": r["src"], "Destino": r["dst"],
            "F1 macro": m["f1_macro"], "F1 macro IC inf": m["f1_macro_lo"], "F1 macro IC sup": m["f1_macro_hi"],
            "FPR benigno destino": m["fpr"], "FPR IC inf": m["fpr_lo"], "FPR IC sup": m["fpr_hi"],
            "Falsos positivos": m["fp"], "Benignos destino": r["n_benign"],
            "Recall ataque": m["recall"], "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"],
            "MCC": m["mcc"], "MCC IC inf": m["mcc_lo"], "MCC IC sup": m["mcc_hi"], "Acuracia": m["acc"],
            "Limiar (origem)": r["threshold"],
            "F1 macro A (modelo no proprio dominio de destino)": f1_a_dst,
            "Delta F1 vs A destino (pp)": 100 * (m["f1_macro"] - f1_a_dst),
            "F1 macro A (mesmo modelo na origem)": f1_a_src,
            "Delta F1 vs A origem (pp)": 100 * (m["f1_macro"] - f1_a_src) if r["src"] != "COMB" else np.nan,
        })
    return pd.DataFrame(out)


def family_table(rows: list[dict]) -> pd.DataFrame:
    out = []
    for r in rows:
        for f in FAMILIES:
            if f in r["family_recall"]:
                out.append({"Direcção": label(r["src"], r["dst"]), "Modelo": MODEL_NAMES[r["key"]], "Família": f,
                            "Recall": r["family_recall"][f],
                            "Vista no treino de origem": "sim" if r["family_seen"][f] else "**NÃO**"})
    return pd.DataFrame(out)


def plot_degradation(tab: pd.DataFrame) -> None:
    a = a_f1()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    series = [("Cenário A (treino no destino)", "#4C72B0"), ("Cenário B (treino no outro domínio)", "#DD8452"),
              ("Cenário B (treino combinado)", "#55A868")]
    for ax, dst in zip(axes, ("UNSW", "CIC2018")):
        other = "CIC2018" if dst == "UNSW" else "UNSW"
        x = np.arange(len(B_MODELS))
        vals = [[a[(dst, k)] for k in B_MODELS],
                [tab[(tab.Origem == other) & (tab.Destino == dst) & (tab.key == k)]["F1 macro"].iloc[0] for k in B_MODELS],
                [tab[(tab.Origem == "COMB") & (tab.Destino == dst) & (tab.key == k)]["F1 macro"].iloc[0] for k in B_MODELS]]
        for i, ((name, color), v) in enumerate(zip(series, vals)):
            bars = ax.bar(x + (i - 1) * 0.27, v, 0.27, label=name, color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=1)
        ax.set_xticks(x, [MODEL_NAMES[k] for k in B_MODELS], fontsize=9)
        ax.set_title(f"Teste do {DOMAIN_SHORT[dst]} ({te.DOMAINS[dst]})", fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("F1 macro no teste")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.5, frameon=False)
    fig.suptitle("F1 macro no mesmo domínio (Cenário A) e entre domínios (Cenário B)", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES_DIR / "cenario_B_degradacao.png", dpi=200)
    plt.close(fig)


def write_summary(tab: pd.DataFrame, fam: pd.DataFrame, ttl: pd.DataFrame, ttl_fpr: pd.DataFrame) -> None:
    def ci(r, k, lo, hi, d=4):
        return f"{r[k]:.{d}f} [{r[lo]:.{d}f}; {r[hi]:.{d}f}]"

    synth = pd.DataFrame([{
        "Direcção": r["Direccao"], "Modelo": r["Modelo"],
        "F1 macro [IC 95%]": ci(r, "F1 macro", "F1 macro IC inf", "F1 macro IC sup"),
        "FPR benigno destino [IC 95%]": ci(r, "FPR benigno destino", "FPR IC inf", "FPR IC sup", 5),
        "Falsos positivos / benignos": f"{int(r['Falsos positivos']):,} / {int(r['Benignos destino']):,}",
        "Recall": f"{r['Recall ataque']:.4f}", "PR-AUC": f"{r['PR-AUC']:.4f}",
        "MCC [IC 95%]": ci(r, "MCC", "MCC IC inf", "MCC IC sup"),
        "Δ F1 vs A no destino (pp)": f"{r['Delta F1 vs A destino (pp)']:+.2f}",
        "Δ F1 vs A na origem (pp)": "—" if np.isnan(r["Delta F1 vs A origem (pp)"]) else f"{r['Delta F1 vs A origem (pp)']:+.2f}",
    } for _, r in tab.iterrows()])

    fam_p = fam.pivot_table(index=["Direcção", "Família", "Vista no treino de origem"], columns="Modelo",
                            values="Recall", sort=False).reset_index()
    fam_p = fam_p[["Direcção", "Família", "Vista no treino de origem"] + [MODEL_NAMES[k] for k in B_MODELS]]

    ttl_t = ttl.set_index("Direcção").T.reset_index().rename(columns={"index": "Indicador"})

    notes = NOTES_DIR / "cenario_B.md"
    obs = notes.read_text(encoding="utf-8").strip() if notes.exists() else "_(por preencher)_"
    body = f"""
Modelos: {", ".join(MODEL_NAMES[k] for k in B_MODELS)} (a Regressão Logística como referência linear). Nas direcções UNSW → CIC-2018 e CIC-2018 → UNSW são usados os modelos do Cenário A **sem qualquer reajuste**: pré-processador, hiperparâmetros e limiar de decisão do domínio de origem. No treino combinado, a procura aleatória usou uma amostra de {te.TUNE_N:,} fluxos do treino combinado (estratificada por domínio e Attack), a melhor combinação foi re-treinada no treino combinado completo e o limiar foi fixado na validação combinada. IC 95% por bootstrap ({te.BOOTSTRAP:,} reamostragens). A *FPR benigno destino* é a fracção de fluxos benignos do teste de destino classificados como ataque. "Δ F1 vs A no destino" compara com o mesmo tipo de modelo treinado no próprio domínio de destino (mesmo conjunto de teste); "Δ F1 vs A na origem" compara com o desempenho do mesmo modelo no teste do seu domínio de origem.

### Síntese

{df_to_markdown(synth)}

Figura: results/figures/cenario_B_degradacao.png. Tabela completa: results/tables/cenario_B.csv.

### Recall por família harmonizada

**NÃO** = a família não existe no treino de origem (Reconhecimento só existe no UNSW; Força bruta só existe no CIC-2018), ou seja, o modelo nunca viu exemplos dela. Para *Benigno*, o valor é 1 − FPR.

{df_to_markdown(fam_p, "{:.4f}")}

### Desvio do TTL

Fluxos benignos do teste de destino cujo MIN_TTL ou MAX_TTL fica fora do que foi observado no tráfego benigno do treino de origem, segundo três critérios: (i) fora do intervalo [mín; máx]; (ii) fora do intervalo robusto [P1; P99] (percentis 1 e 99); (iii) valor exacto nunca visto no benigno de origem. Tabelas em results/tables/cenario_B_ttl.csv e cenario_B_ttl_fpr.csv.

{df_to_markdown(ttl_t)}

FPR dos modelos da origem nos fluxos benignos de destino, separando os fluxos pelo critério (iii) e pelo critério (ii):

{df_to_markdown(ttl_fpr, "{:.5f}")}

### Observações

{obs}
"""
    update_summary_section("Cenário B", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        run_cross()
        run_combined()
    rows = load_b()
    tab = b_table(rows)
    tab.drop(columns=["key", "Origem", "Destino"]).to_csv(TABLES_DIR / "cenario_B.csv", index=False, encoding="utf-8")
    fam = family_table(rows)
    fam.to_csv(TABLES_DIR / "cenario_B_familias.csv", index=False, encoding="utf-8")
    ttl, ttl_fpr = ttl_shift()
    plot_degradation(tab)
    write_summary(tab, fam, ttl, ttl_fpr)
    MON.log(f"Concluído. Tempo total {MON.elapsed() / 60:.1f} min; pico de memória {MON.peak_gb():.2f} GB")


if __name__ == "__main__":
    main()
