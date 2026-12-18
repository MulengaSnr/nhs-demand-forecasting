.PHONY: setup data backtest evaluate forecast app lint format test check

setup:   ## Create the virtual environment and install dependencies
	uv sync

data:    ## Download NHS England files and build data/processed/panel.csv
	uv run python -m nhs_forecast.data.build

backtest: ## Score every model on past data and save the tables in reports/ (about 30 minutes; ONLY="lgbm_drop" reruns just that model)
	OMP_NUM_THREADS=1 uv run python -m nhs_forecast.evaluation.run $(if $(ONLY),--only $(ONLY))

evaluate: ## Run the final test. ONCE ONLY: read docs/DESIGN.md, section 4, first
	OMP_NUM_THREADS=1 uv run python -m nhs_forecast.evaluation.final

forecast: ## Forecast the next 12 months and save them for the app
	OMP_NUM_THREADS=1 uv run python -m nhs_forecast.forecast

app:     ## Open the app in a browser
	uv run streamlit run app/streamlit_app.py

lint:    ## Static checks (PEP 8, imports, docstrings, common bugs)
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix formatting and safe lint issues
	uv run ruff format .
	uv run ruff check --fix .

test:    ## Run the test suite with coverage
	uv run pytest --cov=src --cov-report=term-missing

check: lint test  ## Everything CI runs
