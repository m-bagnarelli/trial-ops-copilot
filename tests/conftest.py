import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "neo4j: needs a running Neo4j (skipped if unreachable)")


@pytest.fixture(scope="session")
def neo4j_driver():
    """Driver for a THROWAWAY Neo4j: the tests wipe it.

    Opt-in: set NEO4J_TEST_URI (e.g. bolt://localhost:7687). Without it these tests are skipped,
    so a plain `pytest` never touches your development graph.
    """
    from neo4j import GraphDatabase
    from neo4j.exceptions import ServiceUnavailable

    uri = os.environ.get("NEO4J_TEST_URI")
    if not uri:
        pytest.skip("NEO4J_TEST_URI not set (Neo4j integration tests are opt-in)")
    auth = (
        os.environ.get("NEO4J_TEST_USER", "neo4j"),
        os.environ.get("NEO4J_TEST_PASSWORD", "change-me-locally"),
    )
    driver = GraphDatabase.driver(uri, auth=auth)
    try:
        driver.verify_connectivity()
    except (ServiceUnavailable, OSError, ValueError) as exc:
        driver.close()
        pytest.skip(f"Neo4j not reachable at {uri}: {exc}")
    yield driver
    driver.close()
