"""Stage 5 — Evaluation, Critique, and the Perception Bottleneck."""

import sys
from setuptools import setup, find_packages

if sys.version_info < (3, 10):
    sys.exit("Python ≥ 3.10 required")

setup(
    name="mmrm-stage5",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.2.0",
        "transformers>=4.47.0",
        "peft>=0.11.0",
        "accelerate>=0.30.0",
        "datasets>=2.20.0",
        "pyyaml>=6.0",
        "wandb>=0.17.0",
        "Pillow",
        "scipy",
        "matplotlib",
        "pandas",
        "tqdm",
    ],
)
