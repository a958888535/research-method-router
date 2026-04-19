PYTHON ?= python
PIP ?= $(PYTHON) -m pip

.PHONY: install test validate route-check diagnose-demo build-demo lint format

install:
	$(PIP) install -e .[dev]

test:
	pytest tests -q

validate:
	$(PYTHON) scripts/validate_router_assets.py
	$(PYTHON) scripts/sanity_check_routes.py

route-check:
	$(PYTHON) scripts/research_cli.py diagnose \
		--prompt "Analyze how governance affects carbon disclosure quality." \
		--output exports/research_runs/demo/diagnosis.json \
		--report-output exports/research_runs/demo/diagnosis.md

diagnose-demo: route-check

build-demo:
	$(PYTHON) scripts/research_cli.py build-run-package \
		--prompt "Estimate the effect of governance on carbon disclosure using panel data." \
		--tabular-input examples/demo_firms.csv \
		--target-column disclosure_score \
		--entity-column firm_id \
		--time-column year \
		--output-root exports/research_runs

lint:
	ruff check src tests scripts
	black --check src tests scripts

format:
	black src tests scripts
	ruff check src tests scripts --fix
