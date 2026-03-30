from setuptools import setup, find_packages

setup(
    name="log-anomaly-vae",
    package_dir={'': 'src'},
    version="0.1.0",
    description=(
        "Log message anomaly detection via LSTM-VAE sequence embedding "
        "and Isolation Forest / One-Class SVM / LOF outlier detection."
    ),
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/g0nezen00dle/log-anomaly-vae",
    license="MIT",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.23",
        "pandas>=1.5",
        "scikit-learn>=1.2",
        "tensorflow>=2.12",
    ],
    extras_require={
        "aws": ["boto3>=1.26", "pyarrow>=11.0"],
        "dev": ["pytest>=7.0", "ruff", "mypy"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords="anomaly-detection vae lstm log-analysis isolation-forest",
)
