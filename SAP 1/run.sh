#!/bin/bash

# Adoption Simulation Backend - Startup Script for Unix/Linux/Mac

echo ""
echo "╔════════════════════════════════════════════════════════════════════════════════╗"
echo "║ Persona-Based Adoption Simulation Backend                                      ║"
echo "║ Enterprise-Grade Two-Phase Probabilistic Adoption Simulation                   ║"
echo "╚════════════════════════════════════════════════════════════════════════════════╝"
echo ""

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    echo "Installing dependencies..."
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

echo ""
echo "Available commands:"
echo "  1. python main.py              - Start FastAPI server"
echo "  2. python test_integration.py  - Run integration tests"
echo "  3. python example_client.py    - Run example API client"
echo ""
echo "Starting FastAPI server..."
echo "Server will be available at: http://localhost:8000"
echo "API Docs: http://localhost:8000/docs"
echo ""

python main.py
