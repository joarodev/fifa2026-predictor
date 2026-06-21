#!/bin/bash
# SETUP — PREDICTOR FIFA 2026
# Crea el venv, instala dependencias y registra el kernel Jupyter
# Uso: bash setup.sh

set -e

echo "🐍 Creando entorno virtual..."
python3 -m venv venv

echo "⚡ Activando entorno..."
source venv/Scripts/activate

echo "📦 Actualizando pip..."
python.exe -m pip install --upgrade pip

echo "📦 Instalando dependencias..."
pip install -r requirements.txt

echo "📓 Registrando kernel Jupyter..."
python -m ipykernel install --user --name=fifa2026 --display-name "Pytvhon (FIFA 2026)"

echo "📄 Verificando .env..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "   ⚠  Se creó .env desde .env.example. Completar las API keys antes de correr el notebook."
else
    echo "   ✓  .env encontrado."
fi

echo ""
echo "✅ Setup completo."
echo ""
echo "Para activar el entorno en el futuro:"
echo "   source venv/bin/activate"
echo ""
echo "Para abrir el notebook:"
echo "   jupyter notebook notebooks/FIFA_2026_Entrenamiento.ipynb"