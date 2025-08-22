#!/usr/bin/env python3

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ai-model-benchmarking",
    version="1.0.0",
    author="AI Research Team",
    author_email="research@example.com",
    description="A comprehensive benchmarking framework for AI model performance comparison",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/ai-model-benchmarking",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Software Development :: Testing",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0.0",
            "pytest-cov>=3.0.0",
            "black>=21.0.0",
            "flake8>=4.0.0",
            "mypy>=0.910"
        ],
        "deep-learning": [
            "torch>=1.10.0",
            "tensorflow>=2.7.0"
        ],
        "nlp": [
            "transformers>=4.15.0",
            "tokenizers>=0.11.0"
        ],
        "vision": [
            "opencv-python>=4.5.0",
            "pillow>=8.0.0"
        ]
    },
    entry_points={
        "console_scripts": [
            "ai-benchmark=benchmark:main",
            "ai-train-models=train_models:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["config_examples/*.json", "config_examples/*.yaml", "models/*.py"],
    },
)