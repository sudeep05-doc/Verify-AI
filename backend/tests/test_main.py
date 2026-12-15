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


def _link_result(verdict="Not enough evidence"):
    return {"overall_verdict": verdict, "claims": [],
            "plain": {"tone": "unclear", "answer": "Can't tell", "summary": "", "breakdown": ""}}


def _signals_page(*kinds, title="Some headline", domain="example.com"):
    page = _page()
    page.title, page.domain, page.site = title, domain, ""
    page.signals = [{"kind": kind, "tone": "warn", "text": kind} for kind in kinds]
    return page


def test_satire_site_answer():
    result = _link_result("Mostly supported")
    main._link_answer(result, _signals_page("satire", domain="theonion.com"), {"result": "unclear"}, {})
    assert result["plain"]["answer"] == "SATIRE: not real news"
    assert result["overall_verdict"] == "Mostly refuted"


def test_fact_check_article_answer_reports_its_finding():
    result = _link_result("Mixed")
    page = _signals_page("fact_checker", title="Old video of motorcade falsely viral as Modi's", domain="altnews.in")
    main._link_answer(result, page, {"result": "matches"}, {})
    assert result["plain"]["answer"] == "Trusted FACT-CHECK"
    assert "false or misleading" in result["plain"]["summary"]


def test_story_confirmed_by_two_other_outlets_is_likely_real():
    result = _link_result()
    cross = {"searched": True, "disputing": [],
             "reporting": [{"name": "Reuters"}, {"name": "The Hindu"}]}
    main._link_answer(result, _signals_page(), {"result": "matches"}, cross)
    assert result["plain"]["answer"] == "Likely REAL"
    assert "Reuters and The Hindu" in result["plain"]["summary"]
    assert main._cross_check_signal(cross, None)["tone"] == "good"


def test_unconfirmed_story_stays_cant_tell():
    result = _link_result()
    cross = {"searched": True, "reporting": [], "disputing": []}
    main._link_answer(result, _signals_page(), {"result": "matches"}, cross)
    assert result["plain"]["answer"] == "Can't tell"
    assert "No other trusted news outlet" in result["plain"]["summary"]
    assert main._cross_check_signal(cross, None)["tone"] == "warn"


def test_debunked_story_becomes_likely_fake_unless_widely_reported():
    debunk = [{"name": "BOOM Fact Check", "title": "Video of woman blaming Punjab CM is AI-edited",
               "url": "https://www.boomlive.in/x", "published": "2026-12-15", "verdict": "false"}]

    def fresh():
        return {"overall_verdict": "Not enough evidence", "plain": {"tone": "unclear", "answer": "Can't tell"}}

    result = fresh()
    main._apply_fact_checks(result, debunk, reporting=0)
    assert result["plain"]["answer"] == "Likely FAKE" and "BOOM" in result["plain"]["summary"]
    assert result["overall_verdict"] == "Mostly refuted"

    result = fresh()
    main._apply_fact_checks(result, debunk, reporting=3)
    assert result["plain"]["answer"] == "Disputed"

    result = fresh()
    main._apply_fact_checks(result, [], reporting=0)
    assert result["plain"]["answer"] == "Can't tell"
    assert main._fact_check_signal(debunk)["tone"] == "bad"


def test_satire_and_fact_check_pages_keep_their_answer():
    debunk = [{"name": "Snopes", "title": "Fake: story is false", "url": "u", "published": "", "verdict": "false"}]
    result = {"overall_verdict": "Mostly refuted", "plain": {"tone": "fake", "answer": "SATIRE: not real news"}}
    main._apply_fact_checks(result, debunk, reporting=0)
    assert result["plain"]["answer"] == "SATIRE: not real news"
