.PHONY: install test train-mnist train-cifar sample visualize clean help

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install in editable mode
	pip install -e .

install-dev:  ## Install with dev + eval dependencies
	pip install -e ".[dev,eval]"

test:  ## Run all tests
	python -m pytest tests/ -v

train-mnist:  ## Train on MNIST
	python -m ddpm.train --config configs/mnist.yaml

train-cifar:  ## Train on CIFAR-10
	python -m ddpm.train --config configs/cifar10.yaml

train-fashion:  ## Train on Fashion-MNIST
	python -m ddpm.train --config configs/fashion_mnist.yaml

sample:  ## Generate samples (set CKPT=path/to/checkpoint.pt)
	python -m ddpm.sample --checkpoint $(CKPT) --method ddim --ddim_steps 50

visualize:  ## Generate all visualization figures
	python -m ddpm.visualize schedules --output figures/schedules.png
	python -m ddpm.visualize forward --config configs/mnist.yaml --output figures/forward_process.png

clean:  ## Remove outputs, figures, and caches
	rm -rf outputs/ figures/ __pycache__ .pytest_cache ddpm/__pycache__ tests/__pycache__
