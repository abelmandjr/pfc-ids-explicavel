"""Pseudonimização dos endereços IPv4 de um CSV de fluxos com Crypto-PAn (preservação de prefixo).

Crypto-PAn (Xu, Fan, Ammar e Moon, 2002): dois endereços que partilham um prefixo de n bits continuam
a partilhar um prefixo de n bits depois da pseudonimização. A estrutura de sub-redes mantém-se, mas os
endereços reais não são revelados. O mapeamento é determinístico para uma dada chave.

A chave (32 bytes: 16 para a chave AES-128 e 16 para o "pad") é lida da variável de ambiente
PFC_CRYPTOPAN_KEY, em hexadecimal (64 caracteres). Nunca é escrita em disco nem guardada no repositório.
Para gerar uma chave nova:  python src/pseudonymize.py --gerar-chave

Uso:  set PFC_CRYPTOPAN_KEY=<64 hex>   (PowerShell: $env:PFC_CRYPTOPAN_KEY = "<64 hex>")
      python src/pseudonymize.py entrada.csv saida.csv [--colunas IPV4_SRC_ADDR IPV4_DST_ADDR]
"""
import argparse
import ipaddress
import os
import secrets
import sys

import pandas as pd
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

KEY_ENV = "PFC_CRYPTOPAN_KEY"
DEFAULT_COLUMNS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]
CHUNK_ROWS = 500_000


class CryptoPAn:
    """Crypto-PAn para IPv4, equivalente à implementação de referência (Xu et al., C++)."""

    def __init__(self, key: bytes):
        if len(key) != 32:
            raise ValueError("A chave Crypto-PAn tem de ter 32 bytes (64 caracteres hexadecimais).")
        self._enc = Cipher(algorithms.AES(key[:16]), modes.ECB()).encryptor()
        pad = self._enc.update(key[16:])          # pad = AES_K(segunda metade da chave)
        self._pad = int.from_bytes(pad[:4], "big")
        self._pad_tail = pad[4:]                  # bytes 4..15 do bloco de entrada vêm sempre do pad
        self._cache: dict[int, int] = {}

    def anonymize_int(self, addr: int) -> int:
        if addr in self._cache:
            return self._cache[addr]
        otp = 0
        for i in range(32):
            # i primeiros bits do endereço original seguidos dos restantes bits do pad
            mask = (0xFFFFFFFF << (32 - i)) & 0xFFFFFFFF if i else 0
            first4 = (addr & mask) | (self._pad & ~mask & 0xFFFFFFFF)
            out = self._enc.update(first4.to_bytes(4, "big") + self._pad_tail)
            otp |= (out[0] >> 7) << (31 - i)      # bit mais significativo da cifra
        self._cache[addr] = anon = otp ^ addr
        return anon

    def anonymize(self, ip: str) -> str:
        return str(ipaddress.IPv4Address(self.anonymize_int(int(ipaddress.IPv4Address(ip)))))


def load_key() -> bytes:
    value = os.environ.get(KEY_ENV)
    if not value:
        sys.exit(f"ERRO: defina a variável de ambiente {KEY_ENV} com a chave (64 caracteres hexadecimais). "
                 f"Gere uma com: python src/pseudonymize.py --gerar-chave")
    try:
        key = bytes.fromhex(value.strip())
    except ValueError:
        sys.exit(f"ERRO: {KEY_ENV} não é hexadecimal válido.")
    if len(key) != 32:
        sys.exit(f"ERRO: {KEY_ENV} tem {len(key)} bytes; são precisos 32 (64 caracteres hexadecimais).")
    return key


def pseudonymize_frame(df: pd.DataFrame, pan: CryptoPAn, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        uniq = df[col].dropna().unique()
        mapping = {ip: pan.anonymize(ip) for ip in uniq}
        df[col] = df[col].map(mapping)
    return df


def pseudonymize_csv(src: str, dst: str, columns: list[str], key: bytes) -> int:
    pan = CryptoPAn(key)
    n = 0
    for i, chunk in enumerate(pd.read_csv(src, chunksize=CHUNK_ROWS, dtype={c: str for c in columns})):
        missing = [c for c in columns if c not in chunk.columns]
        if missing:
            sys.exit(f"ERRO: colunas em falta no CSV: {missing}")
        pseudonymize_frame(chunk, pan, columns).to_csv(dst, mode="w" if i == 0 else "a", header=i == 0, index=False)
        n += len(chunk)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", nargs="?")
    ap.add_argument("saida", nargs="?")
    ap.add_argument("--colunas", nargs="+", default=DEFAULT_COLUMNS)
    ap.add_argument("--gerar-chave", action="store_true", help="imprime uma chave aleatória nova e termina")
    args = ap.parse_args()
    if args.gerar_chave:
        print(secrets.token_hex(32))
        print("Guarde esta chave fora do repositório (gestor de palavras-passe). Sem ela não é possível "
              "repetir o mesmo mapeamento.", file=sys.stderr)
        return
    if not (args.entrada and args.saida):
        ap.error("indique o ficheiro de entrada e o de saída")
    if os.path.abspath(args.entrada) == os.path.abspath(args.saida):
        ap.error("o ficheiro de saída tem de ser diferente do de entrada")
    n = pseudonymize_csv(args.entrada, args.saida, args.colunas, load_key())
    print(f"{n:,} fluxos pseudonimizados ({', '.join(args.colunas)}) -> {args.saida}")


if __name__ == "__main__":
    main()
