"""Armazenamento dos alertas em SQLite, com a decisão do analista."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DECISOES = ("verdadeiro positivo", "falso positivo")

SCHEMA = """
CREATE TABLE IF NOT EXISTS alertas (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    recebido_em     TEXT NOT NULL,          -- ISO 8601, UTC
    variante        TEXT NOT NULL,
    id_fluxo        TEXT,
    ip_origem       TEXT,
    ip_destino      TEXT,
    porto_destino   TEXT,
    probabilidade   REAL NOT NULL,
    limiar          REAL NOT NULL,
    familia         TEXT NOT NULL,
    prob_familia    REAL NOT NULL,
    top_atributos   TEXT NOT NULL,          -- JSON
    shap            TEXT NOT NULL,          -- JSON: contribuição de cada atributo
    valores         TEXT NOT NULL,          -- JSON: valores originais dos atributos
    valor_base      REAL NOT NULL,
    decisao         TEXT CHECK (decisao IN ('verdadeiro positivo', 'falso positivo')),
    analista        TEXT,
    nota            TEXT,
    decidido_em     TEXT
);
CREATE INDEX IF NOT EXISTS ix_alertas_recebido ON alertas (recebido_em);
"""


def ligar(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    con.execute("PRAGMA journal_mode=WAL")
    return con


def agora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def inserir_alertas(con: sqlite3.Connection, alertas: list[dict], variante: str, limiar: float, base: float) -> list[int]:
    ts = agora()
    ids = []
    with con:
        for a in alertas:
            ident = a.get("identificacao", {})
            cur = con.execute(
                "INSERT INTO alertas (recebido_em, variante, id_fluxo, ip_origem, ip_destino, porto_destino, "
                "probabilidade, limiar, familia, prob_familia, top_atributos, shap, valores, valor_base) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, variante, ident.get("id_fluxo"), ident.get("IPV4_SRC_ADDR"), ident.get("IPV4_DST_ADDR"),
                 ident.get("L4_DST_PORT") or (str(int(a["valores"]["L4_DST_PORT"])) if "L4_DST_PORT" in a["valores"] else None),
                 a["probabilidade"], limiar, a["familia"], a["prob_familia"],
                 json.dumps(a["top_atributos"], ensure_ascii=False), json.dumps(a["shap"]),
                 json.dumps(a["valores"]), base))
            ids.append(cur.lastrowid)
    return ids


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in ("top_atributos", "shap", "valores"):
        d[k] = json.loads(d[k])
    return d


def listar(con, desde=None, ate=None, familias=None, prob_min=0.0, decisao=None, limite=5000) -> list[dict]:
    q, args = "SELECT * FROM alertas WHERE probabilidade >= ?", [prob_min]
    if desde:
        q += " AND recebido_em >= ?"; args.append(desde)
    if ate:
        q += " AND recebido_em <= ?"; args.append(ate)
    if familias:
        q += f" AND familia IN ({','.join('?' * len(familias))})"; args += list(familias)
    if decisao == "por decidir":
        q += " AND decisao IS NULL"
    elif decisao in DECISOES:
        q += " AND decisao = ?"; args.append(decisao)
    q += " ORDER BY id DESC LIMIT ?"; args.append(limite)
    return [_row(r) for r in con.execute(q, args)]


def obter(con, alerta_id: int) -> dict | None:
    r = con.execute("SELECT * FROM alertas WHERE id = ?", (alerta_id,)).fetchone()
    return _row(r) if r else None


def decidir(con, alerta_id: int, decisao: str, analista: str | None, nota: str | None) -> bool:
    if decisao not in DECISOES:
        raise ValueError(f"decisão inválida: {decisao}")
    with con:
        cur = con.execute("UPDATE alertas SET decisao = ?, analista = ?, nota = ?, decidido_em = ? WHERE id = ?",
                          (decisao, analista, nota, agora(), alerta_id))
    return cur.rowcount == 1
