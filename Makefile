.PHONY: setup part1 part2 test report clean

setup:
	bash setup.sh

part1:
	python -m src.supervised.train_models

part2:
	python -B src/optimization/experiment.py --max-evals 1000 --n-seeds 10

test:
	python -B tests/test_problem.py
	python -B tests/test_genetic.py
	python -B tests/test_swarm.py
	python -B tests/test_immune.py
	python -B tests/test_experiment.py

report:
	cd reports && pdflatex relatorio.tex && pdflatex relatorio.tex

clean:
	find src -name '__pycache__' -type d -exec rm -rf {} +
	rm -f reports/*.aux reports/*.log reports/*.out
