"""Compara um CSV de fluxos capturado com o formato do NF-UNSW-NB15-v2.

Verifica: nomes e ordem das colunas, tipos, intervalos de valores, percentagem de nulos e sinais de
escala diferente (p. ex. durações em segundos em vez de milissegundos). O perfil de referência é
calculado uma vez a partir de uma amostra aleatória do CSV original e guardado em
results/tables/perfil_referencia_UNSW.csv.

Uso:  python src/check_features.py captura.csv [--amostra 200000] [--relatorio results/verificacao.md]
Código de saída: 0 = compatível, 1 = há problemas a corrigir.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from config import DATASETS, SEED, TABLES_DIR, TARGET_ATTACK, TARGET_BINARY

REF_PROFILE = TABLES_DIR / "perfil_referencia_UNSW.csv"
STRING_COLS = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", TARGET_ATTACK}
# colunas que podem existir na captura sem pertencer ao formato NF-v2 (usadas só para etiquetar)
ALLOWED_EXTRA = {"FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "Familia", "Ambiguo"}
OPTIONAL = {TARGET_BINARY, TARGET_ATTACK}  # etiquetas: ausentes numa captura ainda por etiquetar
SCALE_RATIO = 10      # razão entre medianas (valores > 0) a partir da qual se suspeita de outra escala
OUT_OF_RANGE = 0.05   # fracção de valores fora de [P0,1; P99,9] da referência considerada anómala


def kind(s: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(s):
        v = s.dropna()
        return "inteiro" if len(v) == 0 or np.all(np.mod(v, 1) == 0) else "real"
    return "texto"


def profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(df.columns):
        s = df[c]
        r = {"ordem": i, "coluna": c, "tipo": kind(s), "pct_nulos": 100 * s.isna().mean()}
        if r["tipo"] != "texto":
            v = s.dropna().astype("float64")
            pos = v[v > 0]
            r.update(minimo=v.min(), p0_1=v.quantile(0.001), p50=v.median(), p99_9=v.quantile(0.999),
                     maximo=v.max(), mediana_positivos=pos.median() if len(pos) else np.nan,
                     pct_zeros=100 * (v == 0).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def reference_profile(n: int) -> pd.DataFrame:
    if REF_PROFILE.exists():
        return pd.read_csv(REF_PROFILE)
    path = DATASETS["UNSW"]
    total = sum(1 for _ in open(path, encoding="utf-8")) - 1
    rng = np.random.default_rng(SEED)
    keep = set(rng.choice(total, size=min(n, total), replace=False) + 1)
    df = pd.read_csv(path, skiprows=lambda i: i > 0 and i not in keep, dtype={c: str for c in STRING_COLS})
    prof = profile(df)
    prof.to_csv(REF_PROFILE, index=False, encoding="utf-8")
    return prof


def compare(cap: pd.DataFrame, ref: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Devolve (tabela por atributo, problemas, avisos)."""
    problems, warnings = [], []
    ref_cols = ref["coluna"].tolist()
    cap_cols = list(cap.columns)
    required = [c for c in ref_cols if c not in OPTIONAL]
    missing = [c for c in required if c not in cap_cols]
    extra = [c for c in cap_cols if c not in ref_cols]
    if missing:
        problems.append(f"Atributos em falta: {', '.join(missing)}")
    unexpected = [c for c in extra if c not in ALLOWED_EXTRA]
    if unexpected:
        problems.append(f"Colunas não previstas no formato NF-v2: {', '.join(unexpected)}")
    if [c for c in extra if c in ALLOWED_EXTRA]:
        warnings.append(f"Colunas auxiliares presentes (removidas antes do modelo): "
                        f"{', '.join(c for c in extra if c in ALLOWED_EXTRA)}")
    common_order = [c for c in cap_cols if c in ref_cols]
    expected_order = [c for c in ref_cols if c in cap_cols]
    if common_order != expected_order:
        problems.append("A ordem das colunas difere da do NF-UNSW-NB15-v2 "
                        "(o pré-processador reordena por nome, mas convém corrigir o template do nProbe).")
    if not (set(OPTIONAL) & set(cap_cols)):
        warnings.append("Sem colunas Label/Attack: captura ainda por etiquetar (usar src/label_controlled.py).")

    cap_prof = profile(cap[[c for c in cap_cols if c in ref_cols]]).set_index("coluna")
    rows = []
    for _, r in ref.iterrows():
        c = r["coluna"]
        row = {"Atributo": c, "Tipo ref.": r["tipo"], "Estado": "ok", "Notas": ""}
        if c not in cap_prof.index:
            row.update(Estado="opcional ausente" if c in OPTIONAL else "EM FALTA")
            rows.append(row)
            continue
        p = cap_prof.loc[c]
        notes = []
        row.update({"Tipo captura": p["tipo"], "% nulos": p["pct_nulos"]})
        if p["tipo"] != r["tipo"] and not (r["tipo"] == "real" and p["tipo"] == "inteiro"):
            notes.append(f"tipo {p['tipo']} (esperado {r['tipo']})")
        if p["pct_nulos"] > 0:
            notes.append(f"{p['pct_nulos']:.2f}% nulos (referência: {r['pct_nulos']:.2f}%)")
        if r["tipo"] != "texto" and p["tipo"] != "texto":
            v = cap[c].dropna().astype("float64")
            out = float(((v < r["p0_1"]) | (v > r["p99_9"])).mean()) if len(v) else 0.0
            row.update({"Mín.": p["minimo"], "Máx.": p["maximo"], "Mediana": p["p50"], "Mediana ref.": r["p50"],
                        "% fora [P0,1; P99,9] ref.": 100 * out})
            if p["minimo"] < 0 <= r["minimo"]:
                notes.append("valores negativos (não existem na referência)")
            mp, mr = p["mediana_positivos"], r["mediana_positivos"]
            if pd.notna(mp) and pd.notna(mr) and mr > 0 and mp > 0:
                ratio = mp / mr
                row["Razão medianas (>0)"] = ratio
                if ratio >= SCALE_RATIO or ratio <= 1 / SCALE_RATIO:
                    hint = " — possível ms vs s" if 500 <= ratio <= 2000 or 1 / 2000 <= ratio <= 1 / 500 else ""
                    notes.append(f"escala diferente? mediana (>0) {ratio:.3g}× a da referência{hint}")
            if out > OUT_OF_RANGE:
                notes.append(f"{100 * out:.1f}% dos valores fora de [P0,1; P99,9] da referência")
            if r["pct_zeros"] < 100 and p["pct_zeros"] == 100:
                notes.append("sempre 0 (o nProbe pode não estar a exportar este campo)")
        if notes:
            row.update(Estado="verificar", Notas="; ".join(notes))
        rows.append(row)
    tab = pd.DataFrame(rows)
    hard = tab["Estado"].isin(["EM FALTA"]) | tab["Notas"].str.contains("tipo |escala diferente|negativos|sempre 0")
    for _, r in tab[hard & (tab["Estado"] != "EM FALTA")].iterrows():
        problems.append(f"{r['Atributo']}: {r['Notas']}")
    for _, r in tab[~hard & (tab["Estado"] == "verificar")].iterrows():
        warnings.append(f"{r['Atributo']}: {r['Notas']}")
    return tab, problems, warnings


def report_md(path_csv: str, n: int, tab: pd.DataFrame, problems: list[str], warnings: list[str]) -> str:
    from utils import df_to_markdown
    status = "**COMPATÍVEL**" if not problems else f"**{len(problems)} problema(s) a corrigir**"
    lines = [f"# Verificação de atributos — {path_csv}", "", f"{n:,} fluxos analisados. Resultado: {status}.", ""]
    if problems:
        lines += ["## Problemas", ""] + [f"- {p}" for p in problems] + [""]
    if warnings:
        lines += ["## Avisos", ""] + [f"- {w}" for w in warnings] + [""]
    lines += ["## Por atributo", "", df_to_markdown(tab.fillna(""), "{:,.4g}")]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captura")
    ap.add_argument("--amostra", type=int, default=200_000, help="fluxos da referência usados no perfil")
    ap.add_argument("--relatorio", help="ficheiro markdown onde escrever o relatório")
    args = ap.parse_args()
    ref = reference_profile(args.amostra)
    cap = pd.read_csv(args.captura, dtype={c: str for c in STRING_COLS})
    tab, problems, warnings = compare(cap, ref)
    md = report_md(args.captura, len(cap), tab, problems, warnings)
    if args.relatorio:
        with open(args.relatorio, "w", encoding="utf-8") as f:
            f.write(md)
    print(f"{len(cap):,} fluxos; {len(problems)} problema(s), {len(warnings)} aviso(s).")
    for p in problems:
        print("  PROBLEMA:", p)
    for w in warnings:
        print("  aviso:   ", w)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
