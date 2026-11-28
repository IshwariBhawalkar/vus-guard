import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


@pytest.fixture(scope="session")
def resolver():
    from vusguard.resolve import Resolver
    return Resolver()


@pytest.fixture(scope="session")
def reference():
    from vusguard.reference import load_reference
    return load_reference()


@pytest.fixture(scope="session")
def catalogue(resolver):
    return resolver.catalogue


@pytest.fixture(scope="session")
def batch(resolver):
    """Resolved batch recomputed in memory (independent of the committed CSV)."""
    b = resolver.resolve_catalogue_vus()
    b["v1_p_resistant"] = b["v1_p_resistant"].round(4)
    return b
