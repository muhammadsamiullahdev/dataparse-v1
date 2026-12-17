.PHONY: run dev backend frontend test clean

# Run both backend and frontend together with a single command
run:
	@./run.sh

dev:
	@./run.sh

# Run backend individually
backend:
	@.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

# Run frontend individually
frontend:
	@npm --prefix frontend run dev

# Run pytest test suite
test:
	@.venv/bin/pytest tests/

# Clean temporary files and caches
clean:
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache

