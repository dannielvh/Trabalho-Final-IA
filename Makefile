.PHONY: setup part1 part2 sync-report report all test clean

setup:
	bash setup.sh

part1:
	python -m src.supervised.train_models

part2:
	python -B src/optimization/experiment.py --max-evals 1000 --n-seeds 10

sync-report:
	python scripts/sync_report_figures.py

report: sync-report
	cd reports && pdflatex relatorio.tex && pdflatex relatorio.tex

all: part1 part2 sync-report report

test:
	python -B tests/test_problem.py
	python -B tests/test_genetic.py
	python -B tests/test_swarm.py
	python -B tests/test_immune.py
	python -B tests/test_experiment.py

clean:
	find src -name '__pycache__' -type d -exec rm -rf {} +
	rm -f reports/*.aux reports/*.log reports/*.out
