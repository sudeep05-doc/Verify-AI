"""Shared test setup: mocked tests never read the local Wikipedia copy."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

import wikilocal


@pytest.fixture(autouse=True)
def _no_local_wikipedia(monkeypatch, request):
    if "real_model" not in request.node.name:
        monkeypatch.setattr(wikilocal, "get", lambda: None)
    yield


@pytest.fixture(autouse=True)
def _no_wikidata_disk_cache(monkeypatch):
    # Tests never read or write the real Wikidata cache on disk.
    import websearch
    monkeypatch.setattr(websearch, "_wikidata_cache", None)
    yield


@pytest.fixture(autouse=True)
def _no_web_search(monkeypatch, request):
    # Mocked tests never reach the live web; web tests switch it on themselves.
    import detector
    monkeypatch.setattr(detector, "WEB_SEARCH", False)
    yield
