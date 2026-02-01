# Makefile for video dubbing project

.PHONY: install install-dev test lint format clean setup download-models help

# Python interpreter
PYTHON := python3.11

# Default target
help:
	@echo "Available commands:"
	@echo "  make install         Install base dependencies"
	@echo "  make install-dev     Install with development dependencies"
	@echo "  make install-all     Install all optional dependencies"
	@echo "  make setup           Full project setup"
	@echo "  make download-models Download model weights"
	@echo "  make test            Run tests"
	@echo "  make lint            Run linters"
	@echo "  make format          Format code"
	@echo "  make clean           Clean temporary files"

# Install base dependencies
install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e .

# Install with development dependencies
install-dev:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

# Install all optional dependencies
install-all:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[all]"

# Install for Apple Silicon (MLX)
install-mlx:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[mlx,diarization,tts,translation]"

# Full project setup
setup: install-all
	@echo "Creating directories..."
	mkdir -p output temp cache weights samples config
	@echo "Copying example config..."
	cp -n config/config.example.yaml config/config.yaml 2>/dev/null || true
	@echo "Creating .env file..."
	cp -n .env.example .env 2>/dev/null || true
	@echo ""
	@echo "Setup complete!"
	@echo "Next steps:"
	@echo "1. Edit .env and add your HuggingFace token"
	@echo "2. Run: make download-models"
	@echo "3. Run: dubbing process video.mp4 --target-lang es"

# Download model weights
download-models:
	$(PYTHON) scripts/download_models.py

# Run tests
test:
	pytest tests/ -v --cov=dubbing --cov-report=term-missing

# Run tests without coverage
test-quick:
	pytest tests/ -v

# Run linters
lint:
	ruff check src/
	mypy src/dubbing/

# Format code
format:
	black src/ tests/ scripts/ examples/
	isort src/ tests/ scripts/ examples/

# Clean temporary files
clean:
	rm -rf temp/*
	rm -rf cache/*
	rm -rf __pycache__
	rm -rf src/dubbing/__pycache__
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf *.egg-info
	rm -rf build/
	rm -rf dist/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# Clean all including outputs
clean-all: clean
	rm -rf output/*
	rm -rf samples/*

# Run the CLI
run:
	dubbing --help

# Process a video (example)
process:
	@echo "Usage: make process VIDEO=path/to/video.mp4 LANG=es"
	@test -n "$(VIDEO)" || (echo "VIDEO not set" && exit 1)
	dubbing process $(VIDEO) --target-lang $(LANG)

# Docker build (for future use)
docker-build:
	docker build -t dubbing-pipeline .

# Check environment
check-env:
	@echo "Python version:"
	@$(PYTHON) --version
	@echo ""
	@echo "Checking dependencies..."
	@$(PYTHON) -c "import torch; print(f'PyTorch: {torch.__version__}')" 2>/dev/null || echo "PyTorch: Not installed"
	@$(PYTHON) -c "import mlx; print(f'MLX: Available')" 2>/dev/null || echo "MLX: Not installed"
	@$(PYTHON) -c "import pyannote.audio; print(f'PyAnnote: Available')" 2>/dev/null || echo "PyAnnote: Not installed"
	@$(PYTHON) -c "import TTS; print(f'Coqui TTS: Available')" 2>/dev/null || echo "Coqui TTS: Not installed"
	@echo ""
	@echo "Environment variables:"
	@test -n "$$HF_TOKEN" && echo "HF_TOKEN: Set" || echo "HF_TOKEN: Not set"
