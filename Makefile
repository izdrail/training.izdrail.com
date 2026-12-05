.PHONY: test test-rust test-python test-frontend build-frontend dev worker

test: test-python test-frontend test-rust

test-rust:
	cargo test -p vfs-core

test-python:
	cd workers/hf_trainer && .venv/bin/python -m pytest tests -q

test-frontend:
	npx vitest run

build-frontend:
	npx vite build

dev:
	npm run dev

worker:
	cd workers/hf_trainer && .venv/bin/python -m hf_trainer

setup-python:
	cd workers/hf_trainer && python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
	@echo "Install torch for your platform, e.g.:"
	@echo "  workers/hf_trainer/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu"
