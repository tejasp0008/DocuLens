# DocuLens - reproducible build and experiment targets.
#
# Quick start on a clean checkout:
#     make setup
#     make all
#
# Every target runs inside the project virtualenv at $(VENV).

VENV        ?= .venv
PY          ?= python3
PYTHON      := $(VENV)/bin/python
PIP         := $(VENV)/bin/pip
DOCULENS    := $(VENV)/bin/doculens
CONFIG      ?= configs/default.yaml
JOBS        ?=
JOBS_FLAG   := $(if $(JOBS),--jobs $(JOBS),)
PORT        ?= 8000
CHROME      ?= /Applications/Google Chrome.app/Contents/MacOS/Google Chrome

.DEFAULT_GOAL := help
.PHONY: eval-agent eval-failures classifier-variance decide serve-mcp build-index eval-retrieval eval-extraction help setup data generate degrade run ablate report paper demo test lint format all bundles corpus hash-data check-data llm-check eval-ocr eval-ocr-probe classifier clean clean-results

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1m%-14s\033[0m %s\n", $$1, $$2}'

$(PYTHON):
	$(PY) -m venv $(VENV)

setup: $(PYTHON) ## Create the virtualenv and install pinned dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .
	@echo
	@echo "Checking for Tesseract OCR ..."
	@command -v tesseract >/dev/null 2>&1 \
		&& tesseract --version | head -1 \
		|| (echo "WARNING: tesseract not found on PATH."; \
		    echo "  macOS:  brew install tesseract"; \
		    echo "  Ubuntu: sudo apt-get install -y tesseract-ocr"; \
		    echo "  Windows: winget install -e --id UB-Mannheim.TesseractOCR")

generate: ## Generate the synthetic clean corpus
	$(DOCULENS) -c $(CONFIG) generate

degrade: ## Apply every degradation at every severity level
	$(DOCULENS) -c $(CONFIG) degrade

data: generate degrade ## Build the full dataset (clean + degraded)

run: ## Evaluate baseline and pipelines on the test split
	$(DOCULENS) -c $(CONFIG) run $(JOBS_FLAG)

ablate: ## Leave-one-stage-out ablation of the headline pipeline
	$(DOCULENS) -c $(CONFIG) ablate $(JOBS_FLAG)

report: ## Write tables, charts and figures from existing results
	$(DOCULENS) -c $(CONFIG) report

paper: ## Build the four-page IEEE write-up at paper/DocuLens_IEEE.pdf
	$(PYTHON) scripts/make_paper_figure.py -c $(CONFIG)
	@test -x "$(CHROME)" || (echo "Chrome not found at $(CHROME)."; \
	    echo "Set CHROME=/path/to/chrome, or open paper/paper.html and print to PDF."; exit 1)
	cd paper && "$(CHROME)" --headless --disable-gpu --no-pdf-header-footer \
	    --print-to-pdf=DocuLens_IEEE.pdf --virtual-time-budget=10000 paper.html
	@echo "wrote paper/DocuLens_IEEE.pdf"

bundles: ## Generate labelled claim bundles and check them against the rules
	$(DOCULENS) -c $(CONFIG) generate-bundles --check

corpus: ## Index the policy and KYC clause corpus
	$(DOCULENS) -c $(CONFIG) build-corpus-manifest

hash-data: ## Re-record SHA-256 hashes of all generated data (intentional changes)
	$(DOCULENS) -c $(CONFIG) hash-data

check-data: ## Verify generated data against its recorded hashes
	$(DOCULENS) -c $(CONFIG) check-data

llm-check: ## Send one tiny request through the configured LLM provider
	$(DOCULENS) -c $(CONFIG) llm-check

eval-ocr: ## Compare OCR engines on the test split, resumably (DOCS=6 LABEL=x for a subset)
	$(DOCULENS) -c $(CONFIG) eval-ocr $(if $(DOCS),--docs $(DOCS),) $(if $(LABEL),--label $(LABEL),) $(if $(CONDITIONS),--conditions $(CONDITIONS),)

eval-ocr-probe: ## Time a few images per OCR method and project the full job, without running it
	$(DOCULENS) -c $(CONFIG) eval-ocr --probe $(if $(PROBE),$(PROBE),5) $(if $(DOCS),--docs $(DOCS),) $(if $(CONDITIONS),--conditions $(CONDITIONS),)

classifier: ## Train both document classifiers and evaluate them on the test split
	$(DOCULENS) -c $(CONFIG) train-classifier --model baseline
	$(DOCULENS) -c $(CONFIG) train-classifier --model cnn
	$(DOCULENS) -c $(CONFIG) eval-classifier --all-models

all: ## Full reproduction: data, evaluation, ablation, failures and report
	$(DOCULENS) -c $(CONFIG) all $(JOBS_FLAG)
	@echo
	@echo "Verifying generated data against data/hashes.csv ..."
	$(DOCULENS) -c $(CONFIG) check-data

demo: ## Serve the live demo UI at http://127.0.0.1:$(PORT)
	@$(PYTHON) -c "import flask" 2>/dev/null || $(PIP) install flask
	$(PYTHON) demo/app.py -c $(CONFIG) --port $(PORT)

decide: ## Decide a sample of test bundles from their page images (LIMIT=10)
	$(PYTHON) -m doculens.cli decide --split test --limit $(or $(LIMIT),10)

eval-agent: ## API-free end-to-end evaluation on the test split (run once for the report)
	$(PYTHON) -m doculens.cli eval-agent

eval-failures: ## Failure analysis and classifier trace for the test evaluation
	$(PYTHON) -m doculens.cli eval-failures

classifier-variance: ## Summarise the ten CNN seeds and run the enhanced-page ablation
	$(PYTHON) -m doculens.cli classifier-variance --ablation

serve-mcp: ## Serve the six tools over MCP on stdio
	$(PYTHON) -m doculens.cli serve-mcp

build-index: ## Build the clause retrieval index
	$(PYTHON) -m doculens.cli build-index

eval-retrieval: ## Score bm25, dense and hybrid retrieval on the test queries
	$(PYTHON) -m doculens.cli eval-retrieval --split test

eval-extraction: ## Score rules field extraction on the stored OCR transcripts
	$(PYTHON) -m doculens.cli eval-extraction --extractor rules

test: ## Run the test suite
	$(PYTHON) -m pytest

lint: ## Lint with ruff
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format: ## Auto-format with ruff
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

clean-results: ## Delete generated results and outputs (keeps the dataset)
	rm -rf results/* outputs/*
	touch results/.gitkeep outputs/.gitkeep

clean: clean-results ## Delete the dataset as well
	rm -rf data/clean data/degraded data/*.csv
	touch data/.gitkeep
