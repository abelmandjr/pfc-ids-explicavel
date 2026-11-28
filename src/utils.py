"""Utilitários partilhados: medição de recursos e actualização do RESULTS_SUMMARY.md."""
import re
import time

import pandas as pd
import psutil

from config import RESULTS_SUMMARY


class ResourceMonitor:
    """Mede o tempo decorrido e o pico de memória (working set) do processo."""

    def __init__(self):
        self.proc = psutil.Process()
        self.t0 = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def peak_gb(self) -> float:
        info = self.proc.memory_info()
        peak = getattr(info, "peak_wset", None) or getattr(info, "peak_rss", None) or info.rss
        return peak / 1024**3

    def log(self, msg: str) -> None:
        rss = self.proc.memory_info().rss / 1024**3
        print(f"[{self.elapsed():7.1f}s | RAM {rss:5.2f} GB] {msg}", flush=True)


def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:,.4f}") -> str:
    """Tabela markdown sem depender do pacote tabulate."""
    def fmt(v):
        if isinstance(v, float):
            return floatfmt.format(v)
        if isinstance(v, int):
            return f"{v:,}"
        return str(v)

    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def update_summary_section(title: str, body: str) -> None:
    """Escreve (ou substitui) a secção '## title' no RESULTS_SUMMARY.md."""
    text = RESULTS_SUMMARY.read_text(encoding="utf-8") if RESULTS_SUMMARY.exists() else "# Resumo de resultados para o PFC\n"
    section = f"## {title}\n\n{body.strip()}\n"
    pattern = re.compile(rf"^## {re.escape(title)}\n.*?(?=^## |\Z)", re.S | re.M)
    if pattern.search(text):
        text = pattern.sub(lambda _: section + "\n", text)
    else:
        text = text.rstrip() + "\n\n" + section
    RESULTS_SUMMARY.write_text(text.rstrip() + "\n", encoding="utf-8")
