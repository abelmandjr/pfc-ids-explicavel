"""Capturas de ecrã do painel (para o relatório). Requer a API a correr e alertas na base de dados
(app/demo.py). Arranca o painel Streamlit, regista algumas decisões através da interface, como um analista,
e guarda 4 imagens em results/figures/prototipo/.

Uso:  python app/capturas.py          (usa o Google Chrome instalado, via Playwright)
"""
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import train_eval as te  # noqa: E402
from app.motor import load_config  # noqa: E402

OUT = ROOT / "results" / "figures" / "prototipo"
PAINEL = "http://127.0.0.1:8501"
API = load_config()["painel"]["api_url"]


def esperar(url: str, timeout: int = 90) -> None:
    for _ in range(timeout):
        try:
            if requests.get(url, timeout=2).ok:
                return
        except requests.ConnectionError:
            pass
        time.sleep(1)
    sys.exit(f"sem resposta de {url}")


def verdade(alerta: dict) -> bool:
    """Etiqueta real do fluxo (o id_fluxo do demo é <domínio>-<índice no teste>)."""
    dom, idx = alerta["id_fluxo"].rsplit("-", 1)
    test = TESTES[{"UNSW": "UNSW", "CIC": "CIC2018"}[dom]]
    return bool(test.loc[int(idx), "Label"] == 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    esperar(f"{API}/saude")
    alertas = requests.get(f"{API}/alertas").json()
    if not alertas:
        sys.exit("Sem alertas na base de dados: correr primeiro app/demo.py")
    painel = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "painel.py"),
                               "--server.headless", "true", "--server.port", "8501",
                               "--browser.gatherUsageStats", "false", "--client.toolbarMode", "viewer"], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        esperar(PAINEL)
        # alertas a decidir: dois verdadeiros e um falso positivo (segundo a etiqueta real do teste)
        por_decidir = [a for a in alertas if not a.get("decisao")]
        vp = [a for a in por_decidir if verdade(a)]
        fp = [a for a in por_decidir if not verdade(a)]
        familias_vistas, escolhidos = set(), []
        for a in vp:
            if a["familia"] not in familias_vistas and len(escolhidos) < 3:
                escolhidos.append((a, "verdadeiro positivo")); familias_vistas.add(a["familia"])
        escolhidos += [(a, "falso positivo") for a in fp[:2]]
        detalhe = next(a for a, _ in escolhidos if a["familia"] == "Negação de serviço") if any(
            a["familia"] == "Negação de serviço" for a, _ in escolhidos) else escolhidos[0][0]

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.25)

            def abrir(query: str, texto: str):
                page.goto(f"{PAINEL}/?{query}")
                page.get_by_text(texto, exact=False).first.wait_for(timeout=60_000)
                page.wait_for_timeout(2500)

            # 2. registar decisões pela interface (como um analista)
            for a, dec in escolhidos:
                abrir(f"pagina=Detalhe+do+alerta&id={a['id']}", "Contribuição de cada atributo")
                page.get_by_label("Analista", exact=True).fill("Analista A")
                page.keyboard.press("Tab")
                if dec == "falso positivo":
                    page.get_by_label("Nota (opcional)", exact=True).fill("Tráfego legítimo: serviço interno conhecido.")
                    page.keyboard.press("Tab")
                page.wait_for_timeout(500)
                page.get_by_role("button", name=f"Marcar como {dec}").click()
                page.get_by_text("registado como", exact=False).first.wait_for(timeout=30_000)

            # 1. lista de alertas (já com as decisões registadas)
            abrir("pagina=Alertas", "Exportar CSV")
            page.screenshot(path=OUT / "01_lista_alertas.png", full_page=True)

            # 3. detalhe com explicação (alerta ainda por decidir, da mesma família do exemplo)
            alvo = next((a for a in vp if a["familia"] == detalhe["familia"] and a["id"] not in {x["id"] for x, _ in escolhidos}),
                        detalhe)
            abrir(f"pagina=Detalhe+do+alerta&id={alvo['id']}", "Contribuição de cada atributo")
            page.screenshot(path=OUT / "02_detalhe_alerta_explicacao.png", full_page=True)

            # 4. explicações globais
            abrir("pagina=Explica%C3%A7%C3%B5es+globais", "Importância média dos atributos")
            page.wait_for_timeout(2000)
            page.screenshot(path=OUT / "03_explicacoes_globais.png", full_page=True)

            # 5. registo das decisões do analista
            abrir("pagina=Decis%C3%B5es+do+analista", "Exportar decisões")
            page.screenshot(path=OUT / "04_registo_decisoes_analista.png", full_page=True)
            browser.close()
        print(f"{len(escolhidos)} decisões registadas pela interface; capturas em {OUT}")
    finally:
        painel.terminate()


TESTES = {d: te.load_split(d, "test") for d in ("UNSW", "CIC2018")}

if __name__ == "__main__":
    main()
