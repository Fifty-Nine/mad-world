.PHONY: setup lint typecheck test check format lint-sg

ifdef IN_NIX_SHELL
  RUN :=
else
  RUN := uv run
endif

all-checks:
	$(RUN) pre-commit run --all-files
	@echo "\nAll checks passed successfully!"

setup:
ifndef IN_NIX_SHELL
	uv sync
endif
	$(RUN) pre-commit install

format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

check: lint lint-sg typecheck
lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

lint-sg:
	$(RUN) ast-grep scan --report-style medium

typecheck:
	$(RUN) ty check .

test:
	$(RUN) pytest

testverbose:
	$(RUN) pytest --verbose
