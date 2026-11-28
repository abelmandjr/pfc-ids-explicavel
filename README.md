# Sistema explicável de detecção de intrusões em redes baseado em Machine Learning

**Projecto Final de Curso (PFC)** — Instituto Superior de Transportes e Comunicações (ISUTC), Maputo, Moçambique

| | |
|---|---|
| **Autor** | Abel Rogério Mandlate Júnior |
| **Supervisor** | MSc. Eng. Ataíde Chilaule |
| **Curso** | Licenciatura em Engenharia e Ciência dos Computadores |
| **Ano** | 2026 |

## Tema

Sistema de detecção de intrusões em redes (NIDS) baseado em fluxos NetFlow e em Machine Learning, com explicações das decisões (SHAP e LIME) e avaliação da generalização entre domínios de rede. A pergunta central é se um modelo treinado numa rede mantém o desempenho noutra rede, e se as explicações ajudam a identificar e a remover os atributos que não generalizam.

O trabalho usa dois conjuntos públicos no formato NetFlow v2 (43 atributos; Sarhan, Layeghy e Portmann, 2022): **NF-UNSW-NB15-v2** e **NF-CSE-CIC-IDS2018-v2**. O código está organizado em:

- **Cenário A** — treino e teste no mesmo conjunto de dados;
- **Cenário B** — treino num conjunto e teste no outro, sem reajuste, e treino combinado;
- **Explicabilidade** — SHAP global e local, estabilidade entre domínios, atributos estáveis, fidelidade, comparação com LIME e ablação de atributos;
- **Cenário C** — utilitários para tratar capturas de tráfego próprias: etiquetagem pelos exercícios de ataque, pseudonimização dos endereços IP (Crypto-PAn) e verificação do formato;
- **Protótipo** — API e painel para o analista, com explicação de cada alerta.

> **Este repositório contém apenas código.** Não inclui dados de tráfego, os conjuntos públicos, modelos treinados nem resultados. A chave de pseudonimização nunca é guardada no repositório: é lida da variável de ambiente indicada em `src/pseudonymize.py`.

## Estrutura do repositório

| Pasta / ficheiro | Conteúdo |
|---|---|
| `src/` | Configuração (`config.py`), preparação dos dados, treino e avaliação (Cenário A), Cenário B, explicabilidade, pré-processador e utilitários do Cenário C (pseudonimização, verificação de atributos, etiquetagem) |
| `app/` | Protótipo: API FastAPI, painel Streamlit, motor de detecção e explicação, preparação dos modelos do protótipo, demonstração e capturas de ecrã |
| `tests/` | Teste dos utilitários do Cenário C com um CSV sintético |
| `requirements.txt`, `requirements-dev.txt` | Dependências (versões fixas, Python 3.13) |
| `docker-compose.yml`, `app/Dockerfile` | Execução do protótipo em contentores |

Pastas criadas pela execução (excluídas pelo `.gitignore`): `data/` (dados), `models/` (modelos treinados), `results/` (tabelas, figuras e resultados intermédios) e `app/dados/` (base de dados de alertas do protótipo).

## Obter os conjuntos de dados

Os conjuntos **não são redistribuídos** e têm de ser obtidos à parte, na página oficial da Universidade de Queensland (UQ):

- **Página dos conjuntos NIDS da UQ:** <https://staff.itee.uq.edu.au/marius/NIDS_datasets/>. Pesquisar "NetFlow datasets UQ NIDS" se o endereço mudar.
- **Registo no repositório institucional UQ eSpace**, indicado nos próprios ficheiros: <https://espace.library.uq.edu.au/view/UQ:ffbb0c1>. A licença e as condições de utilização estão nesse registo.

Descarregar **NF-UNSW-NB15-v2** e **NF-CSE-CIC-IDS2018-v2** e colocar os CSV em `data/raw/`:

```
data/raw/NF-UNSW-NB15-v2.csv          (2 390 275 fluxos, ~0,44 GB)
data/raw/NF-CSE-CIC-IDS2018-v2.csv    (18 893 708 fluxos, ~3,2 GB)
```

Cada ZIP inclui um manifesto SHA-1 (formato BagIt). Usados neste trabalho: `dde9a9e38009ec60121cbb4fd884bf2c7cf5c0b0` (UNSW) e `80ff7fd07e2bc31164197f07fe9d9606ee565f9a` (CIC-2018).

**Referência:** M. Sarhan, S. Layeghy e M. Portmann, "Towards a Standard Feature Set for Network Intrusion Detection System Datasets", *Mobile Networks and Applications*, 27, 357–370, 2022.

## Ambiente

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install -r requirements-dev.txt   # opcional: capturas de ecrã (Playwright) e nbstripout
```

A configuração global (semente 42, caminhos, atributos removidos, mapeamento das famílias de ataque) está em `src/config.py`.

## Como correr

Os comandos executam-se a partir da raiz do repositório, pela ordem abaixo, porque cada etapa usa os resultados da anterior. Cada script reaproveita os resultados intermédios em `results/cache/`; para refazer uma etapa do zero, apagar a respectiva cache.

| Etapa | Comando | Tempo aprox.* | Produz |
|---|---|---|---|
| 1 — Preparação e análise exploratória | `python src/prepare_data.py` | 5 min | `data/processed/*.parquet` e tabelas de composição, harmonização e distribuições em `results/` |
| 2 — Cenário A | `python src/train_eval.py` | 55 min | `models/A_*.joblib`, métricas, hiperparâmetros, matrizes de confusão e curvas PR |
| 3 — Cenário B | `python src/scenario_b.py` | 30 min | `models/B_COMB_*.joblib` e métricas entre domínios |
| 4 — Explicabilidade | `python src/explain.py` | 80 min | `models/V_*.joblib`, importâncias SHAP, atributos estáveis, fidelidade, comparação com LIME |
| 5 — Utilitários do Cenário C | `python tests/teste_captura.py` | < 1 min | valida `src/label_controlled.py`, `src/pseudonymize.py` e `src/check_features.py` |
| 6 — Protótipo | ver abaixo | 10 min | modelos e explicações globais do protótipo, medições dos requisitos |

\* Medido no PC de desenvolvimento descrito em "Requisitos de hardware".

### Protótipo

```bash
python app/preparar_modelos.py        # uma vez: variante de 10 atributos, classificador de família, explicações globais
uvicorn app.api:app --port 8000       # API (documentação interactiva em http://127.0.0.1:8000/docs)
streamlit run app/painel.py           # painel do analista (http://127.0.0.1:8501)
python app/demo.py                    # mede os requisitos de débito e de tempo de explicação
python app/capturas.py                # capturas de ecrã (requirements-dev.txt + Google Chrome)
docker compose up --build             # alternativa: API + painel em contentores (requer models/)
```

O modelo por defeito é o XGBoost treinado no conjunto combinado, com os 39 atributos. As variantes de atributos estáveis escolhem-se em `app/config.toml` (`completo`, `estaveis_13`, `estaveis_10`) ou com a variável de ambiente `PFC_VARIANTE`.

### Cenário C (capturas próprias)

Sequência de tratamento de uma captura já convertida em fluxos NetFlow v2:

1. `python src/label_controlled.py` — etiqueta os fluxos com as janelas dos exercícios de ataque, com os IPs reais;
2. `python src/pseudonymize.py` — pseudonimiza os IPs com Crypto-PAn; a chave é lida da variável de ambiente e nunca é escrita em disco;
3. `python src/check_features.py` — verifica o formato e os atributos.

## Requisitos de hardware

Valores observados no PC de desenvolvimento:
- **Máquina:** Intel Core i7-9750H (6 núcleos / 12 threads), 15,8 GB de RAM, Windows 11, sem GPU.
- **RAM:** pico de 5,7 GB de memória por processo. Por isso o NF-CSE-CIC-IDS2018-v2 é usado como amostra estratificada de cerca de 3 milhões de fluxos, lida em blocos.
- **Recomendado:** 16 GB de RAM e 4 núcleos ou mais.
- **Disco:** cerca de 10 GB livres (CSV originais ~3,7 GB, ZIP ~0,65 GB, partições parquet, modelos e ambiente virtual).
- **GPU:** não é necessária.

## Licença

Código sob a licença MIT (ver [`LICENSE`](LICENSE)). Os conjuntos de dados públicos têm licença própria (ver o registo UQ eSpace).
