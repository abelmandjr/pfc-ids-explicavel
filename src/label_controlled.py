"""Etiqueta os fluxos de uma captura com exercícios de ataque controlados.

Regra: um fluxo é ATAQUE se (i) o IP de origem ou de destino for o de uma máquina atacante e (ii) o
intervalo [FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS] do fluxo se sobrepuser a uma janela de
exercício (alargada por --margem segundos). Recebe o tipo de ataque (coluna Attack) e a família
harmonizada da janela. Todos os outros fluxos são BENIGNOS.

Fluxos do atacante FORA de qualquer janela são ambíguos (tráfego de fundo da máquina atacante ou
ataque fora do horário registado). Ficam como benignos, com a coluna Ambiguo = True, e o seu número é
reportado. Com --fora-janela excluir são removidos.

Janelas (CSV): colunas  inicio, fim, tipo  e, opcionalmente, familia.
  - inicio/fim: data-hora ISO 8601 (p. ex. 2026-11-03T10:15:00+00:00) ou epoch em milissegundos.
    Data-horas sem fuso são interpretadas no fuso de --fuso (por omissão, Europe/Lisbon).
  - familia: Reconhecimento | Negação de serviço | Força bruta | Outros ataques. Se faltar, o tipo tem
    de ser ele próprio o nome de uma família ou uma das categorias do laboratório (LAB_FAMILIAS).
O ground_truth.csv do laboratório (laboratorio/registar_janela_ataque.sh: inicio,fim,categoria,alvo, em UTC)
é aceite tal como está: categoria faz de tipo e a família vem de LAB_FAMILIAS.

A etiquetagem tem de ser feita ANTES da pseudonimização (os IPs dos atacantes são os reais).

Uso:  python src/label_controlled.py captura.csv janelas.csv saida.csv --atacante 192.168.10.66 [...]
"""
import argparse
import sys

import numpy as np
import pandas as pd

from config import FAMILIES, TARGET_ATTACK, TARGET_BINARY, TARGET_FAMILY

TIME_COLS = ("FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS")
ATTACK_FAMILIES = [f for f in FAMILIES if f != "Benigno"]
# Categorias do ground_truth.csv do Cenário C (Adendas 1, 2 e 11), com o mesmo mapeamento do CIC-2018
# ("SQL Injection" -> Outros ataques, "Brute Force -Web" -> Força bruta).
LAB_FAMILIAS = {
    "reconhecimento": "Reconhecimento",
    "negacao_servico": "Negação de serviço",
    "forca_bruta": "Força bruta",
    "A05_injecao": "Outros ataques",
    "A07_autenticacao": "Força bruta",
}


def to_epoch_ms(s: pd.Series, tz: str) -> pd.Series:
    """Converte cada valor (epoch em ms ou data-hora ISO 8601, com ou sem fuso) para epoch em ms."""
    num = pd.to_numeric(s, errors="coerce")
    out = num.copy()
    for i in s.index[num.isna()]:
        t = pd.Timestamp(str(s[i]).strip())
        t = t.tz_localize(tz) if t.tzinfo is None else t
        out[i] = t.tz_convert("UTC").value // 1_000_000
    return out.astype("int64")


def load_windows(path: str, tz: str) -> pd.DataFrame:
    w = pd.read_csv(path)
    w.columns = [c.strip().lower() for c in w.columns]
    if "tipo" not in w.columns and "categoria" in w.columns:
        w = w.rename(columns={"categoria": "tipo"})
    missing = {"inicio", "fim", "tipo"} - set(w.columns)
    if missing:
        sys.exit(f"ERRO: faltam colunas no ficheiro de janelas: {sorted(missing)}")
    w["inicio_ms"], w["fim_ms"] = to_epoch_ms(w["inicio"], tz), to_epoch_ms(w["fim"], tz)
    if (w["fim_ms"] <= w["inicio_ms"]).any():
        sys.exit(f"ERRO: janelas com fim <= início:\n{w[w['fim_ms'] <= w['inicio_ms']]}")
    if "familia" not in w.columns:
        w["familia"] = w["tipo"].map(lambda x: LAB_FAMILIAS.get(str(x).strip(), x))
    w["familia"] = w["familia"].astype(str).str.strip()
    bad = w[~w["familia"].isin(ATTACK_FAMILIES)]
    if len(bad):
        sys.exit(f"ERRO: família desconhecida em {len(bad)} janela(s): {sorted(bad['familia'].unique())}. "
                 f"Valores válidos: {ATTACK_FAMILIES}")
    w = w.sort_values("inicio_ms").reset_index(drop=True)
    overlap = w["inicio_ms"].iloc[1:].to_numpy() < w["fim_ms"].iloc[:-1].to_numpy()
    if overlap.any():
        i = int(np.flatnonzero(overlap)[0])
        if w.loc[i, "tipo"] != w.loc[i + 1, "tipo"]:
            sys.exit(f"ERRO: janelas sobrepostas com tipos diferentes:\n{w.loc[[i, i + 1], ['inicio', 'fim', 'tipo']]}")
    return w


def label(flows: pd.DataFrame, windows: pd.DataFrame, attackers: list[str], margin_s: float) -> pd.DataFrame:
    missing = [c for c in (*TIME_COLS, "IPV4_SRC_ADDR", "IPV4_DST_ADDR") if c not in flows.columns]
    if missing:
        sys.exit(f"ERRO: a captura não tem as colunas {missing} (acrescentar ao template do nProbe; "
                 "ver docs/sensor_setup.md).")
    start = flows[TIME_COLS[0]].astype("int64").to_numpy()
    end = flows[TIME_COLS[1]].astype("int64").to_numpy()
    involved = (flows["IPV4_SRC_ADDR"].isin(attackers) | flows["IPV4_DST_ADDR"].isin(attackers)).to_numpy()
    m = int(margin_s * 1000)
    attack_type = np.full(len(flows), None, dtype=object)
    family = np.full(len(flows), None, dtype=object)
    for _, w in windows.iterrows():
        hit = involved & (start <= w["fim_ms"] + m) & (end >= w["inicio_ms"] - m) & (attack_type == None)  # noqa: E711
        attack_type[hit] = w["tipo"]
        family[hit] = w["familia"]
    is_attack = attack_type != None  # noqa: E711
    out = flows.copy()
    out[TARGET_BINARY] = is_attack.astype("int8")
    out[TARGET_ATTACK] = np.where(is_attack, attack_type, "Benign")
    out[TARGET_FAMILY] = np.where(is_attack, family, "Benigno")
    out["Ambiguo"] = involved & ~is_attack
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captura")
    ap.add_argument("janelas")
    ap.add_argument("saida")
    ap.add_argument("--atacante", nargs="+", required=True, help="IP(s) real(is) da(s) máquina(s) atacante(s)")
    ap.add_argument("--margem", type=float, default=0.0, help="segundos acrescentados a cada lado das janelas")
    ap.add_argument("--fuso", default="Europe/Lisbon", help="fuso das data-horas sem fuso explícito")
    ap.add_argument("--fora-janela", choices=["benigno", "excluir"], default="benigno",
                    help="o que fazer aos fluxos do atacante fora das janelas (por omissão: benigno + Ambiguo)")
    args = ap.parse_args()
    flows = pd.read_csv(args.captura, dtype={"IPV4_SRC_ADDR": str, "IPV4_DST_ADDR": str})
    out = label(flows, load_windows(args.janelas, args.fuso), args.atacante, args.margem)
    n_amb = int(out["Ambiguo"].sum())
    if args.fora_janela == "excluir":
        out = out[~out["Ambiguo"]]
    out.to_csv(args.saida, index=False)
    print(f"{len(flows):,} fluxos: {int(out[TARGET_BINARY].sum()):,} ataques, "
          f"{int((out[TARGET_BINARY] == 0).sum()):,} benignos; {n_amb:,} do atacante fora das janelas "
          f"({'excluídos' if args.fora_janela == 'excluir' else 'mantidos como benignos, Ambiguo=True'}).")
    print(out[out[TARGET_BINARY] == 1].groupby([TARGET_FAMILY, TARGET_ATTACK]).size().to_string())


if __name__ == "__main__":
    main()
