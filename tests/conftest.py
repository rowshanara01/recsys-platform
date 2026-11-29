import pytest

from src.api import MODEL_PATH
from src.train import main as train


@pytest.fixture(scope="session", autouse=True)
def _trained_model():
    if not MODEL_PATH.exists():
        train(verbose=False)
