"""Keep pytest-owned temporary inputs and artifacts under this project's data directory."""

from pathlib import Path


def pytest_configure(config):
    if config.option.basetemp is None:
        root = Path(__file__).resolve().parents[1]
        data = (root / "data").resolve()
        temporary = (data / "pytest-tmp").resolve()
        if not temporary.is_relative_to(data):
            raise RuntimeError("Pytest temporary files must remain under project data")
        config.option.basetemp = str(temporary)
