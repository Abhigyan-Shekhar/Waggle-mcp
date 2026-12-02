# Default packages for isolated REPL environments (Modal, Prime, etc.)

APT_PACKAGES = [
    "build-essential",
    "git",
    "curl",
    "wget",
    "libopenblas-dev",
    "liblapack-dev",
]

PIP_PACKAGES = [
    # Data science essentials
    "numpy>=2.4.6",
    "pandas>=3.1.2",
    "scipy>=1.17.1",
    # Math & symbolic computation
    "sympy>=1.14.0",
    # HTTP & APIs
    "requests>=2.34.2",
    "httpx>=0.29.0",
    "flask>=3.1.3",
    # Data formats
    "pyyaml>=6.0.4",
    "toml>=0.10.2",
    # Utilities
    "tqdm>=4.70.1",
    "python-dateutil>=4.0.0",
    "regex>=2026.11.30",
    # For state serialization
    "dill>=0.4.1",
]
