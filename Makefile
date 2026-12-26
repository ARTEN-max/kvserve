PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PIP ?= $(PYTHON) -m pip
BUILD_DIR ?= build

.PHONY: install develop build test test-cpp bench charts serve clean lint

install:
	$(PIP) install -e ".[dev,bench]"

develop: install

build:
	$(PIP) install -e .

test-cpp:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD_DIR) -j
	$(BUILD_DIR)/kvserve_cpp_tests

test: build test-cpp
	$(PYTHON) -m pytest -q tests

bench: build
	$(PYTHON) -m benchmarks.run

charts:
	$(PYTHON) -m benchmarks.charts

serve: build
	$(PYTHON) -m kvserve serve --host 0.0.0.0 --port 8000

clean:
	rm -rf $(BUILD_DIR) *.egg-info kvserve/*.so kvserve/_C*.so .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
