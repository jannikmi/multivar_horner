.PHONY: lock update install venv hook hookup test tox clean docs

lock:
	uv lock

update:
	uv lock --upgrade

install:
	uv sync --locked --python 3.12 --group docs --extra numba

venv: install

hook:
	uv run pre-commit install
	uv run pre-commit run --all-files

hookup:
	uv run pre-commit autoupdate

test:
	uv run pytest

tox:
	uv run tox

clean:
	rm -rf .pytest_cache .coverage coverage.xml tests/__pycache__ src/__pycache__ mlruns/ .mypyp_cache/

# documentation generation:
# https://docs.readthedocs.io/en/stable/intro/getting-started-with-sphinx.html
docs:
	uv run --group docs $(MAKE) -C docs html
