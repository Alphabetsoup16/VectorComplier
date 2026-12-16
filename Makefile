# Convenience targets — see scripts/README.md for details.
.PHONY: bootstrap test fmt clippy preflight-lite preflight install-vectorc install-manifold lint-python test-python

bootstrap:
	bash scripts/bootstrap-dev.sh

test:
	cargo test --workspace --locked

fmt:
	cargo fmt --all

clippy:
	cargo clippy --workspace --all-targets --locked -- -D warnings

preflight-lite:
	bash scripts/preflight-lite.sh

preflight:
	bash scripts/preflight.sh

install-vectorc:
	cargo install --path crates/vc-cli --locked

install-manifold:
	cargo install --path crates/vc-manifold --locked

lint-python:
	mlx/.venv/bin/ruff check sdk/python mlx
	mlx/.venv/bin/ruff format --check sdk/python mlx
	mlx/.venv/bin/mypy sdk/python/vectorcompiler

test-python:
	cargo build --locked -p vc-manifold
	MANIFOLD_BIN="$(PWD)/target/debug/manifold" PYTHONPATH="$(PWD)/sdk/python" mlx/.venv/bin/pytest sdk/python/tests
