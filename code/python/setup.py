"""Setup configuration for the Chain of Intent package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="chain-of-intent",
    version="0.1.0",
    author="Matthew Long",
    author_email="mlong@yonedai.ai",
    description="A framework for intent preservation in AI systems",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yonedai/chain-of-intent",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "dataclasses>=0.6;python_version<'3.7'",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "isort>=5.10.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
        "viz": [
            "matplotlib>=3.5.0",
            "networkx>=2.8.0",
            "graphviz>=0.20.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "chain-of-intent=chain_of_intent.cli:main",
        ],
    },
    project_urls={
        "Bug Reports": "https://github.com/yonedai/chain-of-intent/issues",
        "Source": "https://github.com/yonedai/chain-of-intent",
        "Documentation": "https://chain-of-intent.readthedocs.io",
    },
)