"""Tradução dos atributos NetFlow v2 para linguagem simples (painel e respostas da API).

"Origem" é quem inicia o fluxo (cliente) e "destino" quem responde (servidor).
"""

NOMES_ATRIBUTOS = {
    "IPV4_SRC_ADDR": "Endereço IP de origem",
    "L4_SRC_PORT": "Porto de origem",
    "IPV4_DST_ADDR": "Endereço IP de destino",
    "L4_DST_PORT": "Porto de destino (serviço contactado)",
    "PROTOCOL": "Protocolo de transporte (TCP, UDP, ICMP…)",
    "L7_PROTO": "Protocolo de aplicação identificado",
    "IN_BYTES": "Bytes enviados pela origem",
    "IN_PKTS": "Pacotes enviados pela origem",
    "OUT_BYTES": "Bytes enviados pelo destino",
    "OUT_PKTS": "Pacotes enviados pelo destino",
    "TCP_FLAGS": "Flags TCP observadas no fluxo",
    "CLIENT_TCP_FLAGS": "Flags TCP enviadas pela origem",
    "SERVER_TCP_FLAGS": "Flags TCP enviadas pelo destino",
    "FLOW_DURATION_MILLISECONDS": "Duração total do fluxo (ms)",
    "DURATION_IN": "Duração do envio da origem (ms)",
    "DURATION_OUT": "Duração da resposta do destino (ms)",
    "MIN_TTL": "TTL mínimo dos pacotes",
    "MAX_TTL": "TTL máximo dos pacotes",
    "LONGEST_FLOW_PKT": "Maior pacote do fluxo (bytes)",
    "SHORTEST_FLOW_PKT": "Menor pacote do fluxo (bytes)",
    "MIN_IP_PKT_LEN": "Menor pacote IP (bytes)",
    "MAX_IP_PKT_LEN": "Maior pacote IP (bytes)",
    "SRC_TO_DST_SECOND_BYTES": "Bytes por segundo da origem",
    "DST_TO_SRC_SECOND_BYTES": "Bytes por segundo do destino",
    "RETRANSMITTED_IN_BYTES": "Bytes retransmitidos pela origem",
    "RETRANSMITTED_IN_PKTS": "Pacotes retransmitidos pela origem",
    "RETRANSMITTED_OUT_BYTES": "Bytes retransmitidos pelo destino",
    "RETRANSMITTED_OUT_PKTS": "Pacotes retransmitidos pelo destino",
    "SRC_TO_DST_AVG_THROUGHPUT": "Débito médio da origem (bit/s)",
    "DST_TO_SRC_AVG_THROUGHPUT": "Débito médio do destino (bit/s)",
    "NUM_PKTS_UP_TO_128_BYTES": "Pacotes até 128 bytes",
    "NUM_PKTS_128_TO_256_BYTES": "Pacotes de 128 a 256 bytes",
    "NUM_PKTS_256_TO_512_BYTES": "Pacotes de 256 a 512 bytes",
    "NUM_PKTS_512_TO_1024_BYTES": "Pacotes de 512 a 1024 bytes",
    "NUM_PKTS_1024_TO_1514_BYTES": "Pacotes de 1024 a 1514 bytes",
    "TCP_WIN_MAX_IN": "Janela TCP máxima da origem",
    "TCP_WIN_MAX_OUT": "Janela TCP máxima do destino",
    "ICMP_TYPE": "Tipo e código ICMP",
    "ICMP_IPV4_TYPE": "Tipo ICMP",
    "DNS_QUERY_ID": "Identificador da pergunta DNS",
    "DNS_QUERY_TYPE": "Tipo de pergunta DNS",
    "DNS_TTL_ANSWER": "TTL da resposta DNS",
    "FTP_COMMAND_RET_CODE": "Código de resposta FTP",
}


def nome_pt(atributo: str) -> str:
    return NOMES_ATRIBUTOS.get(atributo, atributo)
