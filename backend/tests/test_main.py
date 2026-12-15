import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

os.environ["DATABASE_URL"] = "sqlite:///:memory:"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


def test_verify_logs_unexpected_errors_and_returns_service_unavailable(monkeypatch, caplog):
    database = Mock()
    monkeypatch.setattr(
        main.detector,
        "analyze",
        Mock(side_effect=RuntimeError("classifier initialization failed")),
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(HTTPException) as error:
            main.verify(
                main.VerifyIn(text="The Eiffel Tower is located in Paris."),
                SimpleNamespace(id=1),
                database,
            )

    assert error.value.status_code == 503
    assert error.value.detail == "Verification is temporarily unavailable. Please try again later."
    assert "Unexpected error while verifying text" in caplog.text
    assert "Traceback" in caplog.text
    database.rollback.assert_called_once_with()


def test_verify_still_returns_service_unavailable_if_rollback_fails(monkeypatch, caplog):
    database = Mock()
    database.rollback.side_effect = RuntimeError("rollback failed")
    monkeypatch.setattr(
        main.detector,
        "analyze",
        Mock(side_effect=RuntimeError("classifier initialization failed")),
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(HTTPException) as error:
            main.verify(
                main.VerifyIn(text="The Eiffel Tower is located in Paris."),
                SimpleNamespace(id=1),
                database,
            )

    assert error.value.status_code == 503
    assert "Failed to roll back the verification transaction" in caplog.text
