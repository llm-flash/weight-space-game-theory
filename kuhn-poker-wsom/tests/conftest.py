import pytest

from wsom.pool import build_pool, load_pool


@pytest.fixture(scope="session")
def pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("pool")
    build_pool(d, verbose=False)
    return load_pool(d)
