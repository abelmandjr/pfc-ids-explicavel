"""Configuração global do projecto PFC — Sistema explicável de detecção de intrusões."""
from pathlib import Path

# Reprodutibilidade
SEED = 42

# Caminhos
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models"
APP_DIR = ROOT / "app"
RESULTS_SUMMARY = ROOT / "RESULTS_SUMMARY.md"

# Conjuntos de dados (NetFlow v9, 43 atributos — Sarhan, Layeghy e Portmann, 2022)
DATASETS = {
    "UNSW": RAW_DIR / "NF-UNSW-NB15-v2.csv",
    "CIC2018": RAW_DIR / "NF-CSE-CIC-IDS2018-v2.csv",
}

# Atributos espúrios a remover (identificadores que não generalizam)
DROP_FEATURES = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "DNS_QUERY_ID"]

# Colunas alvo
TARGET_BINARY = "Label"   # 0 = benigno, 1 = ataque
TARGET_ATTACK = "Attack"  # nome textual do ataque
TARGET_FAMILY = "Familia"  # família harmonizada (criada na preparação)

FAMILIES = ["Benigno", "Reconhecimento", "Negação de serviço", "Força bruta", "Outros ataques"]

# Mapeamento (aprovado) dos valores de Attack para as famílias harmonizadas.
# Classes fora desta lista interrompem a preparação — não são mapeadas automaticamente.
FAMILY_MAP = {
    "UNSW": {
        "Benign": "Benigno",
        "Reconnaissance": "Reconhecimento",
        "DoS": "Negação de serviço",
        "Analysis": "Outros ataques",
        "Backdoor": "Outros ataques",
        "Exploits": "Outros ataques",
        "Fuzzers": "Outros ataques",
        "Generic": "Outros ataques",
        "Shellcode": "Outros ataques",
        "Worms": "Outros ataques",
    },
    "CIC2018": {
        "Benign": "Benigno",
        "DoS attacks-Hulk": "Negação de serviço",
        "DoS attacks-GoldenEye": "Negação de serviço",
        "DoS attacks-Slowloris": "Negação de serviço",
        "DoS attacks-SlowHTTPTest": "Negação de serviço",
        "DDoS attacks-LOIC-HTTP": "Negação de serviço",
        "DDOS attack-HOIC": "Negação de serviço",
        "DDOS attack-LOIC-UDP": "Negação de serviço",
        "FTP-BruteForce": "Força bruta",
        "SSH-Bruteforce": "Força bruta",
        "Brute Force -Web": "Força bruta",
        "Bot": "Outros ataques",
        "Infilteration": "Outros ataques",
        "Brute Force -XSS": "Outros ataques",
        "SQL Injection": "Outros ataques",
    },
}

# Notas sobre casos ambíguos do mapeamento
FAMILY_NOTES = {
    ("UNSW", "Analysis"): "Ambíguo: inclui varrimentos de portas e análise de HTML/spam; colocado em Outros ataques.",
    ("UNSW", "Fuzzers"): "Ambíguo: envio de dados aleatórios, pode assemelhar-se a DoS ou reconhecimento.",
    ("UNSW", "Generic"): "Ambíguo: técnica genérica contra cifras, sem família clara.",
    ("CIC2018", "Infilteration"): "Ambíguo: inclui varrimentos internos (nmap) após a infiltração.",
    ("CIC2018", "Brute Force -XSS"): "Ambíguo: apesar do nome, é injecção de scripts (ataque web), não força bruta.",
    ("CIC2018", "Bot"): "Comunicação de botnet (C&C), sem família equivalente no UNSW.",
}

# Amostragem do NF-CSE-CIC-IDS2018-v2
CIC_SAMPLE_SIZE = 3_000_000
SMALL_CLASS_THRESHOLD = 50_000  # classes abaixo deste limiar são mantidas na íntegra
CSV_BLOCK_SIZE = 64 << 20       # bytes por bloco na leitura em streaming

# Divisão treino/validação/teste
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}

for _d in (RAW_DIR, PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
