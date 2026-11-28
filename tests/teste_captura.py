"""Teste dos scripts de captura com um pequeno CSV sintético (nada é executado na rede).

Cria uma captura fictícia no formato NF-v2 (+ FLOW_START/END_MILLISECONDS), com valores tirados
de uma amostra do NF-UNSW-NB15-v2 e IPs privados inventados. Depois:
  1. etiqueta-a com janelas de exercícios (label_controlled.py);
  2. pseudonimiza os IPs (pseudonymize.py);
  3. verifica o formato (check_features.py), numa versão correcta e numa versão com erros.

Uso:  python tests/teste_captura.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import DATASETS  # noqa: E402
from pseudonymize import CryptoPAn  # noqa: E402

PY = sys.executable
ATTACKER = "192.168.10.66"
T0 = 1_793_000_000_000  # epoch ms (Nov. 2026)


def run(*args, env=None, ok=(0,)):
    r = subprocess.run([PY, *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}, cwd=ROOT)
    print(f"$ {' '.join(Path(a).name if Path(str(a)).exists() else str(a) for a in args)}  -> {r.returncode}")
    print("  " + (r.stdout + r.stderr).strip().replace("\n", "\n  "))
    assert r.returncode in ok, f"código {r.returncode}"
    return r


def make_capture(n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.read_csv(DATASETS["UNSW"], nrows=50_000).sample(n=n, random_state=0).reset_index(drop=True)
    df = df.drop(columns=["Label", "Attack"])
    hosts = [f"192.168.10.{i}" for i in range(2, 40)]
    df["IPV4_SRC_ADDR"] = rng.choice(hosts, n)
    df["IPV4_DST_ADDR"] = rng.choice(hosts + ["203.0.113.10", "198.51.100.20"], n)  # externos: endereços de documentação (RFC 5737)
    att = rng.random(n) < 0.15
    df.loc[att, "IPV4_SRC_ADDR"] = ATTACKER
    start = T0 + np.sort(rng.integers(0, 3_600_000, n))          # 1 hora de captura
    df.insert(0, "FLOW_START_MILLISECONDS", start)
    df.insert(1, "FLOW_END_MILLISECONDS", start + df["FLOW_DURATION_MILLISECONDS"].to_numpy())
    return df


def main():
    tmp = Path(tempfile.mkdtemp(prefix="pfc_captura_"))
    cap = make_capture()
    cap.to_csv(tmp / "captura.csv", index=False)
    to_iso = lambda ms: pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()
    pd.DataFrame({
        "inicio": [to_iso(T0 + 600_000), to_iso(T0 + 1_800_000), str(T0 + 2_700_000)],
        "fim": [to_iso(T0 + 900_000), to_iso(T0 + 2_100_000), str(T0 + 2_880_000)],
        "tipo": ["nmap -sS", "hping3 SYN flood", "hydra ssh"],
        "familia": ["Reconhecimento", "Negação de serviço", "Força bruta"],
    }).to_csv(tmp / "janelas.csv", index=False)

    print("\n== 1. Etiquetagem")
    run("src/label_controlled.py", tmp / "captura.csv", tmp / "janelas.csv", tmp / "etiquetada.csv",
        "--atacante", ATTACKER)
    lab = pd.read_csv(tmp / "etiquetada.csv")
    a = lab["IPV4_SRC_ADDR"] == ATTACKER
    in_win = np.zeros(len(lab), bool)
    for s, e in [(600_000, 900_000), (1_800_000, 2_100_000), (2_700_000, 2_880_000)]:
        in_win |= (lab["FLOW_START_MILLISECONDS"] <= T0 + e) & (lab["FLOW_END_MILLISECONDS"] >= T0 + s)
    assert (lab["Label"] == (a & in_win).astype(int)).all(), "etiquetas diferentes das esperadas"
    assert (lab["Ambiguo"] == (a & ~in_win)).all()
    assert set(lab.loc[lab["Label"] == 0, "Familia"]) == {"Benigno"}
    print(f"  OK: {int(lab['Label'].sum())} ataques, {int(lab['Ambiguo'].sum())} ambíguos, resto benigno")

    print("\n== 2. Pseudonimização")
    key = os.urandom(32).hex()
    run("src/pseudonymize.py", tmp / "captura.csv", tmp / "x.csv", ok=(1,), env={"PFC_CRYPTOPAN_KEY": ""})
    run("src/pseudonymize.py", tmp / "etiquetada.csv", tmp / "pseudo.csv", env={"PFC_CRYPTOPAN_KEY": key})
    ps = pd.read_csv(tmp / "pseudo.csv")
    assert not set(ps["IPV4_SRC_ADDR"]) & set(lab["IPV4_SRC_ADDR"]), "há IPs originais na saída"
    assert (ps.drop(columns=["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]).equals(
        lab.drop(columns=["IPV4_SRC_ADDR", "IPV4_DST_ADDR"])))
    pan = CryptoPAn(bytes.fromhex(key))
    assert (ps["IPV4_SRC_ADDR"] == lab["IPV4_SRC_ADDR"].map(pan.anonymize)).all()  # determinístico
    p1, p2 = pan.anonymize("192.168.10.5"), pan.anonymize("192.168.10.200")
    assert p1.split(".")[:3] == p2.split(".")[:3], "prefixo /24 não preservado"
    assert key not in (tmp / "pseudo.csv").read_text(encoding="utf-8")
    print(f"  OK: IPs substituídos, prefixos preservados (192.168.10.5 -> {p1}, 192.168.10.200 -> {p2})")

    print("\n== 3. Verificação de atributos (captura correcta)")
    run("src/check_features.py", tmp / "pseudo.csv", "--relatorio", tmp / "verificacao_ok.md")

    print("\n== 4. Verificação de atributos (captura com erros)")
    bad = ps.drop(columns=["TCP_WIN_MAX_OUT"])
    bad["FLOW_DURATION_MILLISECONDS"] = bad["FLOW_DURATION_MILLISECONDS"] / 1000  # segundos
    bad["MIN_TTL"] = 0
    bad = bad[[bad.columns[5], *[c for c in bad.columns if c != bad.columns[5]]]]  # ordem trocada
    bad.loc[:9, "IN_BYTES"] = np.nan
    bad.to_csv(tmp / "erros.csv", index=False)
    r = run("src/check_features.py", tmp / "erros.csv", "--relatorio", tmp / "verificacao_erros.md", ok=(1,))
    for frag in ("TCP_WIN_MAX_OUT", "ordem", "MIN_TTL", "IN_BYTES"):
        assert frag in r.stdout, f"erro não detectado: {frag}"
    print(f"\nTodos os testes passaram. Ficheiros em {tmp}")


if __name__ == "__main__":
    main()
