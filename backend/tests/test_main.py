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


def _page():
    return main.articles.Article(
        url="https://news.example/story", final_url="https://news.example/story", domain="news.example",
        title="Apollo 11 landed on the Moon in 1969", site="News Example", published="2019-07-20",
        text="Apollo 11 was the American spaceflight that first landed humans on the Moon in 1969.",
        signals=[{"kind": "old_news", "tone": "warn", "text": "Old article."}],
    )


def test_verify_link_checks_headline_and_article_and_saves_the_link(monkeypatch):
    database = Mock()
    analyzed = Mock(return_value={"verdict": "Not evaluated", "probability": 0.5, "claims": []})
    monkeypatch.setattr(main.articles, "fetch_article", Mock(return_value=_page()))
    monkeypatch.setattr(main.detector, "analyze", analyzed)
    monkeypatch.setattr(main.detector, "headline_check", Mock(return_value={
        "result": "matches", "quote": "Apollo 11 ...", "scores": {},
    }))

    out = main.verify(main.VerifyIn(url="https://news.example/story"), SimpleNamespace(id=101), database)

    checked_text = analyzed.call_args.args[0]
    assert checked_text.startswith("Apollo 11 landed on the Moon in 1969.\n\n")
    assert out["input_type"] == "url"
    assert out["text"] == "Apollo 11 landed on the Moon in 1969"
    assert out["source"]["domain"] == "news.example"
    assert [s["kind"] for s in out["source"]["signals"]] == ["headline", "old_news"]
    saved = database.add.call_args.args[0]
    assert saved.inputs[0].kind == "url" and saved.inputs[0].url == "https://news.example/story"


def test_verify_link_problem_is_shown_to_the_user(monkeypatch):
    monkeypatch.setattr(main.articles, "fetch_article", Mock(
        side_effect=main.articles.ArticleError("The page could not be opened (HTTP 404).")
    ))
    with pytest.raises(HTTPException) as error:
        main.verify(main.VerifyIn(url="https://news.example/missing"), SimpleNamespace(id=102), Mock())
    assert error.value.status_code == 422
    assert "HTTP 404" in error.value.detail


@pytest.mark.parametrize("body", [{}, {"text": "too short"}, {"url": "   "}])
def test_verify_needs_enough_text_or_a_link(body):
    with pytest.raises(HTTPException) as error:
        main.verify(main.VerifyIn(**body), SimpleNamespace(id=103), Mock())
    assert error.value.status_code == 422
