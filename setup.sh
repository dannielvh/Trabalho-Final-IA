#!/usr/bin/env bash
# ==============================================================================
# Setup script para o Trabalho 2 de Inteligência Artificial (CEFET-MG)
# Autores: Danniel Vieira Holanda & William Douglas Santos Branquinho Leão
# ==============================================================================

set -e

echo "=== Configuração do Ambiente Virtual - Trabalho 2 IA ==="

# 1. Verificar se o python3 está disponível
if ! command -v python3 &> /dev/null; then
    echo "Erro: Python 3 não encontrado. Por favor, instale o python3."
    exit 1
fi

echo "Python detectado: $(python3 --version)"

# 2. Criar ambiente virtual se não existir
VENV_DIR=".venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "Criando ambiente virtual em $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
    echo "Ambiente virtual criado com sucesso."
else
    echo "Ambiente virtual existente encontrado em $VENV_DIR."
fi

# 3. Ativar o ambiente virtual e instalar dependências
echo "Ativando ambiente virtual..."
source "$VENV_DIR/bin/activate"

echo "Instalando / atualizando dependências via pip..."
pip install --upgrade pip
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    pip install numpy pandas scikit-learn matplotlib seaborn scipy tabulate
fi

echo ""
echo "=== Configuração Concluída com Sucesso! ==="
echo ""
echo "Para ativar o ambiente virtual, utilize:"
echo "    source .venv/bin/activate"
echo ""
echo "Para executar os experimentos de Aprendizado Supervisionado:"
echo "    python \"Aprendizado Supervisionado/analise.py\""
echo ""
echo "Para rodar os testes da Parte 2 (Problema 33):"
echo "    python -B \"Problema 33 - Seleção de Genes/tests/test_problem.py\""
echo "    python -B \"Problema 33 - Seleção de Genes/src/experiment.py\""
echo ""
