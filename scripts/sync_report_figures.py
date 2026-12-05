"""
Sincroniza as figuras geradas em results/figures/ com reports/figures/.

O relatório LaTeX referencia nomes específicos (ex.: 11_p33_curva_convergencia.png),
por isso os arquivos da Parte 2 são renomeados durante a cópia. Assim, `make report`
regenera as figuras do PDF a partir dos resultados reproduzíveis.
"""

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RESULTS_FIGURES = ROOT / "results" / "figures"
REPORT_FIGURES = ROOT / "reports" / "figures"

RENOMEAR = {
    "curva_convergencia.png": "11_p33_curva_convergencia.png",
    "boxplot_fitness_e_genes.png": "12_p33_boxplot_comparacao.png",
}


def main() -> None:
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
    if not RESULTS_FIGURES.exists():
        raise FileNotFoundError(
            f"Pasta de figuras não encontrada: {RESULTS_FIGURES}. Rode as Partes 1 e 2 primeiro."
        )

    copiadas = 0
    for origem in sorted(RESULTS_FIGURES.glob("*.png")):
        destino_nome = RENOMEAR.get(origem.name, origem.name)
        shutil.copy2(origem, REPORT_FIGURES / destino_nome)
        copiadas += 1

    print(f"[OK] {copiadas} figuras sincronizadas em {REPORT_FIGURES}")


if __name__ == "__main__":
    main()
