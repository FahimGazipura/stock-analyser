from setuptools import find_packages, setup

setup(
    name="stock-analyser",
    version="1.0.0",
    description="Advanced Stock Analysis Dashboard with ML & Intraday Tools",
    author="Fahim",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.28.0",
        "pandas",
        "numpy",
        "yfinance",
        "plotly",
        "altair",
        "scikit-learn",
        "sqlite3",  # Usually built-in
        "requests"
    ],
    python_requires=">=3.8",
)