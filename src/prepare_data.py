"""Preparação dos conjuntos NF-UNSW-NB15-v2 e NF-CSE-CIC-IDS2018-v2 (secções 5.2.1 e 5.2.2).

Etapas: leitura em blocos, remoção de duplicados exactos (no CIC-2018, sobre o ficheiro completo e
antes da amostragem estratificada), limpeza, harmonização das famílias de ataque, divisão 70/15/15
estratificada, máscara de teste inédito e análise exploratória entre domínios.

Uso:  python src/prepare_data.py            (preparação + EDA)
      python src/prepare_data.py --eda-only (só a EDA, a partir dos parquet já gerados)
"""
import argparse
import gc
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

from config import (CIC_SAMPLE_SIZE, CSV_BLOCK_SIZE, DATASETS, DROP_FEATURES, FAMILY_MAP,
                    FAMILY_NOTES, FIGURES_DIR, PROCESSED_DIR, SEED, SMALL_CLASS_THRESHOLD,
                    SPLIT, TABLES_DIR, TARGET_ATTACK, TARGET_BINARY, TARGET_FAMILY)
from utils import ResourceMonitor, df_to_markdown, update_summary_section

DATASET_NAMES = {"UNSW": "NF-UNSW-NB15-v2", "CIC2018": "NF-CSE-CIC-IDS2018-v2"}
STRING_COLS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", TARGET_ATTACK]

EDA_FEATURES = ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
                "FLOW_DURATION_MILLISECONDS", "MIN_TTL", "MAX_TTL", "L4_DST_PORT"]
EDA_LABELS_PT = {
    "IN_BYTES": "Bytes origem → destino",
    "OUT_BYTES": "Bytes destino → origem",
    "IN_PKTS": "Pacotes origem → destino",
    "OUT_PKTS": "Pacotes destino → origem",
    "FLOW_DURATION_MILLISECONDS": "Duração do fluxo (ms)",
    "MIN_TTL": "TTL mínimo",
    "MAX_TTL": "TTL máximo",
    "L4_DST_PORT": "Porto de destino",
}
KS_SAMPLE = 200_000

MON = ResourceMonitor()


# --------------------------------------------------------------------------- leitura
def _read_header(path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return f.readline().strip().split(",")


def _reader(path):
    cols = _read_header(path)
    types = {c: (pa.string() if c in STRING_COLS else pa.float64()) for c in cols}
    types[TARGET_BINARY] = pa.int8()
    return pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=CSV_BLOCK_SIZE),
        convert_options=pacsv.ConvertOptions(column_types=types, strings_can_be_null=False),
    )


def row_hash(df: pd.DataFrame, cols=None) -> np.ndarray:
    """Hash de 64 bits por linha (para detectar linhas/vectores idênticos sem os guardar)."""
    return pd.util.hash_pandas_object(df[cols] if cols is not None else df, index=False).to_numpy()


def model_features(df: pd.DataFrame) -> list[str]:
    """Atributos de entrada do modelo: tudo excepto alvos e atributos espúrios."""
    return [c for c in df.columns
            if c not in (TARGET_BINARY, TARGET_ATTACK, TARGET_FAMILY) and c not in DROP_FEATURES]


def scan_full_duplicates(key: str) -> tuple[np.ndarray, pd.Series, pd.Series]:
    """1.ª passagem sobre o ficheiro completo: marca a 1.ª ocorrência de cada linha (45 colunas).

    Devolve a máscara `keep` (uma posição por linha do CSV), as contagens originais por classe
    e as contagens por classe após remover os duplicados exactos.
    """
    classes = list(FAMILY_MAP[key])
    code_of = {c: i for i, c in enumerate(classes)}
    hashes, codes, unknown = [], [], set()
    for i, batch in enumerate(_reader(DATASETS[key])):
        df = batch.to_pandas()
        hashes.append(row_hash(df))
        c = df[TARGET_ATTACK].map(code_of)
        if c.isna().any():
            unknown |= set(df.loc[c.isna(), TARGET_ATTACK].unique())
            c = c.fillna(-1)
        codes.append(c.to_numpy(dtype="int8"))
        if i % 20 == 0:
            MON.log(f"{key}: 1.ª passagem, bloco {i}")
    if unknown:
        check_classes(key, unknown)
    h, codes = np.concatenate(hashes), np.concatenate(codes)
    del hashes
    _, first = np.unique(h, return_index=True)
    del h
    keep = np.zeros(len(codes), dtype=bool)
    keep[first] = True
    names = np.array(classes)
    orig = pd.Series(names[codes]).value_counts().sort_values(ascending=False)
    uniq = pd.Series(names[codes[keep]]).value_counts().reindex(orig.index).fillna(0).astype("int64")
    return keep, orig, uniq


def sampling_rates(counts: pd.Series, n_target: int, threshold: int) -> pd.Series:
    """Classes < threshold ficam completas; o restante orçamento é proporcional nas grandes."""
    small = counts[counts < threshold]
    large = counts[counts >= threshold]
    budget = max(n_target - int(small.sum()), 0)
    rates = pd.Series(1.0, index=counts.index)
    if len(large):
        quota = budget * large / large.sum()
        rates[large.index] = np.minimum(quota / large, 1.0)
    return rates


def load_dataset(key: str, rates: pd.Series | None = None, keep: np.ndarray | None = None) -> pd.DataFrame:
    """Lê o CSV em blocos; `keep` filtra linhas por posição e `rates` aplica Bernoulli por classe."""
    rng = np.random.default_rng(SEED)
    parts, offset = [], 0
    for i, batch in enumerate(_reader(DATASETS[key])):
        df = batch.to_pandas()
        n = len(df)
        if keep is not None:
            df = df[keep[offset:offset + n]]
        offset += n
        if rates is not None:
            p = df[TARGET_ATTACK].map(rates).to_numpy()
            df = df[rng.random(len(df)) < p]
        parts.append(df)
        if i % 20 == 0:
            MON.log(f"{key}: bloco {i}, {sum(len(x) for x in parts):,} linhas retidas")
    df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return df


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """float64 → int32 (se inteiro e dentro do intervalo), int64 (se inteiro e fora) ou float32
    (float64 se algum valor exceder o máximo de float32, para não criar infinitos)."""
    i32 = np.iinfo(np.int32)
    f32_max = np.finfo(np.float32).max
    for c in df.columns:
        if c in STRING_COLS or c == TARGET_BINARY:
            continue
        s = df[c]
        finite = s[np.isfinite(s)]
        if len(finite) == len(s) and (finite == np.floor(finite)).all():
            inside = finite.min() >= i32.min and finite.max() <= i32.max
            df[c] = s.astype("int32" if inside else "int64")
        elif finite.abs().max() <= f32_max:
            df[c] = s.astype("float32")
    return df


# --------------------------------------------------------------------------- limpeza
def check_classes(key: str, attacks) -> None:
    unknown = sorted(set(attacks) - set(FAMILY_MAP[key]))
    if unknown:
        print(f"\nERRO: classes de Attack não previstas no mapeamento de {DATASET_NAMES[key]}:")
        for u in unknown:
            print(f"   - {u!r}")
        print("Preparação interrompida — confirma o mapeamento destas classes em src/config.py.")
        sys.exit(2)


def label_conflicts(df: pd.DataFrame) -> dict:
    """Vectores de atributos idênticos com Label ou Attack diferentes (contados, não removidos)."""
    g = pd.DataFrame({"h": row_hash(df, model_features(df)),
                      "y": df[TARGET_BINARY].to_numpy(), "a": df[TARGET_ATTACK].astype(str).to_numpy()})
    agg = g.groupby("h").agg(n=("y", "size"), ny=("y", "nunique"), na=("a", "nunique"))
    lab, att = agg[agg.ny > 1], agg[agg.na > 1]
    return {"vectores_distintos": len(agg),
            "vectores_conflito_label": len(lab), "fluxos_conflito_label": int(lab.n.sum()),
            "vectores_conflito_attack": len(att), "fluxos_conflito_attack": int(att.n.sum())}


def clean(key: str, df: pd.DataFrame, full_dups: int = 0) -> tuple[pd.DataFrame, dict]:
    """Remove duplicados exactos (45 colunas), linhas com inf/nulos e os atributos espúrios."""
    stats = {"linhas_lidas": len(df)}
    feat_cols = [c for c in df.columns if c not in STRING_COLS and c != TARGET_BINARY]

    # 1) duplicados exactos (para o CIC-2018 já removidos no ficheiro completo: full_dups)
    dup = df.duplicated()
    stats["duplicados_removidos"] = int(dup.sum()) + full_dups
    df = df[~dup]

    # 2) infinitos e nulos
    num = df[feat_cols].to_numpy(dtype="float64")
    bad = ~np.isfinite(num).all(axis=1)
    stats.update(valores_infinitos=int(np.isinf(num).sum()), valores_nulos=int(np.isnan(num).sum()),
                 linhas_removidas_inf_nulos=int(bad.sum()))
    del num
    df = df[~bad]

    # 3) atributos espúrios; os duplicados que surgem depois NÃO são removidos
    df = df.drop(columns=[c for c in DROP_FEATURES if c in df.columns]).reset_index(drop=True)
    df = downcast(df)
    stats.update(label_conflicts(df))
    df[TARGET_FAMILY] = df[TARGET_ATTACK].map(FAMILY_MAP[key]).astype("category")
    df[TARGET_ATTACK] = df[TARGET_ATTACK].astype("category")
    stats["linhas_finais"] = len(df)
    MON.log(f"{key}: limpeza concluída {stats}")
    return df, stats


def split_and_save(key: str, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Divisão 70/15/15 estratificada por Attack + máscara teste_inedito."""
    strat = df[TARGET_ATTACK]
    idx = np.arange(len(df))
    tr_val, test = train_test_split(idx, test_size=SPLIT["test"], stratify=strat, random_state=SEED)
    val_frac = SPLIT["val"] / (SPLIT["train"] + SPLIT["val"])
    train, val = train_test_split(tr_val, test_size=val_frac, stratify=strat.iloc[tr_val], random_state=SEED)
    sizes, parts = {}, {}
    for name, ix in (("train", train), ("val", val), ("test", test)):
        part = df.iloc[np.sort(ix)].reset_index(drop=True)
        part.to_parquet(PROCESSED_DIR / f"{key}_{name}.parquet", index=False)
        sizes[name], parts[name] = len(part), part

    # teste_inedito: o vector de atributos do modelo não aparece em nenhum fluxo do treino
    feats = model_features(df)
    train_h = np.unique(row_hash(parts["train"], feats))
    inedito = ~np.isin(row_hash(parts["test"], feats), train_h)
    pd.DataFrame({"teste_inedito": inedito}).to_parquet(PROCESSED_DIR / f"{key}_test_inedito.parquet", index=False)

    t = pd.DataFrame({"Attack": parts["test"][TARGET_ATTACK].astype(str), "inedito": inedito})
    per_class = (t.groupby("Attack")["inedito"].agg(["size", "sum"])
                 .rename(columns={"size": "Fluxos de teste", "sum": "Inéditos"})
                 .sort_values("Fluxos de teste", ascending=False))
    per_class.loc["Total"] = per_class.sum()
    per_class["% inéditos"] = (100 * per_class["Inéditos"] / per_class["Fluxos de teste"]).round(2)
    per_class = per_class.reset_index()
    per_class.insert(0, "Conjunto", DATASET_NAMES[key])
    MON.log(f"{key}: partições guardadas {sizes}; teste inédito {inedito.sum():,}/{len(inedito):,}")
    return sizes, per_class


# --------------------------------------------------------------------------- pipeline
def prepare() -> dict:
    report = {"stats": {}, "harmonizacao": [], "particoes": {}, "inedito": []}

    # NF-UNSW-NB15-v2 — completo
    MON.log("UNSW: leitura completa em blocos")
    df = load_dataset("UNSW")
    check_classes("UNSW", df[TARGET_ATTACK].unique())
    counts_unsw = df[TARGET_ATTACK].value_counts()
    df, report["stats"]["UNSW"] = clean("UNSW", df)
    report["stats"]["UNSW"]["linhas_originais"] = int(counts_unsw.sum())
    report["harmonizacao"].append(("UNSW", counts_unsw, df[TARGET_ATTACK].value_counts()))
    report["particoes"]["UNSW"], ined = split_and_save("UNSW", df)
    report["inedito"].append(ined)
    del df
    gc.collect()

    # NF-CSE-CIC-IDS2018-v2 — duplicados exactos no ficheiro completo, depois amostra estratificada
    MON.log("CIC2018: 1.ª passagem (duplicados exactos no ficheiro completo)")
    keep, counts_cic, uniq_cic = scan_full_duplicates("CIC2018")
    full_dups = int((~keep).sum())
    rates = sampling_rates(uniq_cic, CIC_SAMPLE_SIZE, SMALL_CLASS_THRESHOLD)
    samp = pd.DataFrame({
        "Attack": counts_cic.index,
        "Registos originais": counts_cic.values,
        "Únicos": uniq_cic.values,
        "Taxa de amostragem": rates[counts_cic.index].values,
        "Esperado na amostra": np.round(uniq_cic.values * rates[counts_cic.index].values).astype(int),
    })
    MON.log(f"CIC2018: {counts_cic.sum():,} fluxos, {full_dups:,} duplicados exactos; 2.ª passagem com amostragem")
    df = load_dataset("CIC2018", rates, keep)
    del keep
    gc.collect()
    samp["Na amostra"] = samp["Attack"].map(df[TARGET_ATTACK].value_counts()).fillna(0).astype(int)
    df, report["stats"]["CIC2018"] = clean("CIC2018", df, full_dups)
    report["stats"]["CIC2018"]["linhas_originais"] = int(counts_cic.sum())
    report["harmonizacao"].append(("CIC2018", counts_cic, df[TARGET_ATTACK].value_counts()))
    report["particoes"]["CIC2018"], ined = split_and_save("CIC2018", df)
    report["inedito"].append(ined)
    del df
    gc.collect()

    # tabelas
    rows = []
    for key, orig, final in report["harmonizacao"]:
        for attack, n in orig.items():
            rows.append({
                "Conjunto": DATASET_NAMES[key], "Attack": attack, "Familia": FAMILY_MAP[key][attack],
                "Registos originais": int(n), "Registos apos limpeza": int(final.get(attack, 0)),
                "Nota": FAMILY_NOTES.get((key, attack), ""),
            })
    pd.DataFrame(rows).to_csv(TABLES_DIR / "harmonizacao.csv", index=False, encoding="utf-8")
    samp.to_csv(TABLES_DIR / "amostragem_cic2018.csv", index=False, encoding="utf-8")
    pd.DataFrame(report["stats"]).T.to_csv(TABLES_DIR / "limpeza.csv", encoding="utf-8")
    pd.concat(report["inedito"]).to_csv(TABLES_DIR / "teste_inedito.csv", index=False, encoding="utf-8")
    return report


# --------------------------------------------------------------------------- EDA
def load_processed(key: str, parts=("train", "val", "test"), columns=None) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(PROCESSED_DIR / f"{key}_{p}.parquet", columns=columns) for p in parts],
                     ignore_index=True)


def composition(stats: dict | None = None) -> pd.DataFrame:
    if stats is None:
        stats = pd.read_csv(TABLES_DIR / "limpeza.csv", index_col=0).to_dict(orient="index")
    rows = []
    for key in ("UNSW", "CIC2018"):
        y = load_processed(key, columns=[TARGET_BINARY])[TARGET_BINARY]
        n, att = len(y), int(y.sum())
        rows.append({"Conjunto": DATASET_NAMES[key], "Fluxos totais": n, "Benignos": n - att,
                     "Ataques": att, "% ataques": round(100 * att / n, 2),
                     "Duplicados removidos": int(stats[key]["duplicados_removidos"])})
    comp = pd.DataFrame(rows)
    comp.to_csv(TABLES_DIR / "composicao.csv", index=False, encoding="utf-8")
    return comp


def benign_sample(key: str, n: int = KS_SAMPLE) -> pd.DataFrame:
    """Amostra de tráfego benigno do conjunto de TREINO (o teste fica intocado)."""
    df = pd.read_parquet(PROCESSED_DIR / f"{key}_train.parquet")
    df = df[df[TARGET_BINARY] == 0]
    return df.sample(n=min(n, len(df)), random_state=SEED)


def ks_table(b_unsw: pd.DataFrame, b_cic: pd.DataFrame) -> pd.DataFrame:
    feats = [c for c in b_unsw.columns if c not in (TARGET_BINARY, TARGET_ATTACK, TARGET_FAMILY)]
    rows = []
    for f in feats:
        res = ks_2samp(b_unsw[f].astype("float64"), b_cic[f].astype("float64"))
        rows.append({"Atributo": f, "KS": float(res.statistic), "p-valor": float(res.pvalue),
                     "Mediana UNSW": float(b_unsw[f].median()), "Mediana CIC-2018": float(b_cic[f].median())})
    ks = pd.DataFrame(rows).sort_values("KS", ascending=False).reset_index(drop=True)
    ks.insert(0, "Ordem", range(1, len(ks) + 1))
    ks.to_csv(TABLES_DIR / "ks_atributos.csv", index=False, encoding="utf-8")
    return ks


def plot_distributions(b_unsw: pd.DataFrame, b_cic: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, f in zip(axes.ravel(), EDA_FEATURES):
        a = b_unsw[f].astype("float64").to_numpy() + 1
        b = b_cic[f].astype("float64").to_numpy() + 1
        hi = max(a.max(), b.max(), 10)
        bins = np.logspace(0, np.log10(hi), 50)
        ax.hist(a, bins=bins, alpha=0.55, weights=np.full(len(a), 1 / len(a)),
                label="NF-UNSW-NB15-v2", color="#1f77b4")
        ax.hist(b, bins=bins, alpha=0.55, weights=np.full(len(b), 1 / len(b)),
                label="NF-CSE-CIC-IDS2018-v2", color="#ff7f0e")
        ax.set_xscale("log")
        ax.set_title(EDA_LABELS_PT[f], fontsize=11)
        ax.set_xlabel("valor + 1 (escala logarítmica)")
        ax.set_ylabel("proporção de fluxos")
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Distribuição do tráfego benigno nos dois domínios", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_distribuicoes.png", dpi=200)
    plt.close(fig)


def run_eda(stats: dict | None = None) -> dict:
    MON.log("EDA: composição, KS e histogramas")
    comp = composition(stats)
    b_unsw, b_cic = benign_sample("UNSW"), benign_sample("CIC2018")
    ks = ks_table(b_unsw, b_cic)
    plot_distributions(b_unsw, b_cic)
    return {"composicao": comp, "ks": ks, "n_benign": (len(b_unsw), len(b_cic))}


# --------------------------------------------------------------------------- resumo
def write_summary(report: dict, eda: dict) -> None:
    harm = pd.read_csv(TABLES_DIR / "harmonizacao.csv")
    samp = pd.read_csv(TABLES_DIR / "amostragem_cic2018.csv")
    stats = pd.read_csv(TABLES_DIR / "limpeza.csv", index_col=0)
    ined = pd.read_csv(TABLES_DIR / "teste_inedito.csv")
    part = report.get("particoes") or {
        k: {p: len(pd.read_parquet(PROCESSED_DIR / f"{k}_{p}.parquet", columns=[TARGET_BINARY]))
            for p in ("train", "val", "test")} for k in ("UNSW", "CIC2018")}

    st = stats.reset_index().rename(columns={"index": "Conjunto"})
    st["Conjunto"] = st["Conjunto"].map(DATASET_NAMES)
    clean_tab = st[["Conjunto", "linhas_originais", "linhas_lidas", "duplicados_removidos", "valores_infinitos",
                    "valores_nulos", "linhas_removidas_inf_nulos", "linhas_finais"]].copy()
    clean_tab.columns = ["Conjunto", "Fluxos no CSV", "Fluxos lidos (após amostragem)", "Duplicados exactos removidos",
                         "Valores infinitos", "Valores nulos", "Linhas removidas (inf/nulos)", "Fluxos finais"]
    clean_tab = clean_tab.astype({c: int for c in clean_tab.columns[1:]})

    conf_tab = st[["Conjunto", "linhas_finais", "vectores_distintos", "vectores_conflito_label",
                   "fluxos_conflito_label", "vectores_conflito_attack", "fluxos_conflito_attack"]].copy()
    conf_tab.columns = ["Conjunto", "Fluxos", "Vectores distintos", "Vectores c/ Label em conflito",
                        "Fluxos envolvidos (Label)", "Vectores c/ Attack em conflito", "Fluxos envolvidos (Attack)"]
    conf_tab = conf_tab.astype({c: int for c in conf_tab.columns[1:]})
    conf_tab["% fluxos c/ Label em conflito"] = (100 * conf_tab["Fluxos envolvidos (Label)"] / conf_tab["Fluxos"]).round(3)

    part_tab = pd.DataFrame([{"Conjunto": DATASET_NAMES[k], "Treino (70%)": v["train"],
                              "Validação (15%)": v["val"], "Teste (15%)": v["test"]} for k, v in part.items()])
    fam_tab = harm[["Conjunto", "Attack", "Familia", "Registos originais", "Registos apos limpeza", "Nota"]].fillna("")
    fam_tab.columns = ["Conjunto", "Attack", "Família harmonizada", "Registos originais", "Após limpeza", "Nota"]
    fam_cnt = (harm[harm["Familia"] != "Benigno"].groupby(["Familia", "Conjunto"])["Registos apos limpeza"].sum()
               .unstack(fill_value=0).reset_index().rename(columns={"Familia": "Família"}))
    ks10 = eda["ks"].head(10)[["Ordem", "Atributo", "KS", "Mediana UNSW", "Mediana CIC-2018"]]
    n_small = int((samp["Únicos"] < SMALL_CLASS_THRESHOLD).sum())
    tot = ined[ined["Attack"] == "Total"].set_index("Conjunto")["% inéditos"]
    cic_dups = int(stats.loc["CIC2018", "duplicados_removidos"])

    body = f"""
### Composição dos conjuntos (após limpeza)

{df_to_markdown(eda["composicao"], "{:,.2f}")}

### Limpeza

Ordem: (1) remoção das linhas totalmente duplicadas, comparando as 45 colunas (incluindo IPs e portos) — no NF-CSE-CIC-IDS2018-v2 esta remoção foi feita sobre o ficheiro completo ({int(samp["Registos originais"].sum()):,} fluxos, {cic_dups:,} duplicados) ANTES da amostragem, com um hash de 64 bits por linha; (2) remoção das linhas com valores infinitos ou nulos; (3) remoção dos atributos espúrios ({", ".join(DROP_FEATURES)}). Os vectores que ficam repetidos depois de retirar IPs/portos **não** foram removidos, para manter a distribuição natural do tráfego; o seu efeito é medido com a máscara *teste_inedito* (abaixo).

{df_to_markdown(clean_tab)}

### Amostragem do NF-CSE-CIC-IDS2018-v2

O NF-UNSW-NB15-v2 foi usado completo. Do NF-CSE-CIC-IDS2018-v2, já sem duplicados exactos, retirou-se uma amostra de cerca de {CIC_SAMPLE_SIZE:,} fluxos (limitação de memória: 15,8 GB de RAM), estratificada pela coluna Attack: as {n_small} classes com menos de {SMALL_CLASS_THRESHOLD:,} registos únicos foram mantidas na íntegra e o restante orçamento foi distribuído proporcionalmente pelas classes grandes (amostragem de Bernoulli por classe, semente {SEED}, leitura em blocos). A amostra obtida tem {int(samp["Na amostra"].sum()):,} fluxos.

{df_to_markdown(samp, "{:.4f}")}

### Divisão treino/validação/teste (estratificada por Attack, semente {SEED}, distribuição natural)

{df_to_markdown(part_tab)}

### Teste inédito

Fluxo de teste *inédito* = o seu vector de atributos de entrada do modelo (sem {", ".join(DROP_FEATURES)}) não aparece em nenhum fluxo do treino. Máscaras em data/processed/<conjunto>_test_inedito.parquet; tabela completa em results/tables/teste_inedito.csv. Em termos globais, {tot.get("NF-UNSW-NB15-v2", float("nan")):.2f}% do teste do NF-UNSW-NB15-v2 e {tot.get("NF-CSE-CIC-IDS2018-v2", float("nan")):.2f}% do teste do NF-CSE-CIC-IDS2018-v2 são inéditos.

{df_to_markdown(ined, "{:,.2f}")}

### Conflitos de etiqueta

Vectores de atributos idênticos (após remover os atributos espúrios) que aparecem com Label ou Attack diferentes, contados sobre o conjunto limpo (antes da divisão). Não foram removidos.

{df_to_markdown(conf_tab, "{:,.3f}")}

### Mapeamento das famílias de ataque (results/tables/harmonizacao.csv)

{df_to_markdown(fam_tab)}

Fluxos de ataque por família harmonizada (após limpeza):

{df_to_markdown(fam_cnt)}

**Limitação:** a família *Reconhecimento* só existe no NF-UNSW-NB15-v2 e a família *Força bruta* só existe no NF-CSE-CIC-IDS2018-v2. A avaliação entre domínios destas duas famílias é, por isso, impossível num dos sentidos, e as famílias comuns aos dois conjuntos são apenas *Negação de serviço* e *Outros ataques*.

### Distância entre domínios — 10 atributos com maior estatística KS

Amostras de {eda["n_benign"][0]:,} (UNSW) e {eda["n_benign"][1]:,} (CIC-2018) fluxos benignos, retiradas apenas das partições de treino. Ordenação completa em results/tables/ks_atributos.csv; histogramas em results/figures/eda_distribuicoes.png.

{df_to_markdown(ks10, "{:,.4f}")}

### Recursos

Tempo total de execução: {MON.elapsed() / 60:.1f} min. Pico de memória do processo: {MON.peak_gb():.2f} GB.
"""
    update_summary_section("Preparação dos dados", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eda-only", action="store_true")
    args = ap.parse_args()
    report = {} if args.eda_only else prepare()
    eda = run_eda(report.get("stats"))
    write_summary(report, eda)
    MON.log(f"Concluído. Tempo total {MON.elapsed() / 60:.1f} min; pico de memória {MON.peak_gb():.2f} GB")


if __name__ == "__main__":
    main()
