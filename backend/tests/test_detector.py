import os
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import detector
from evaluate import score_predictions


def test_extract_claims_skips_questions_and_opinions_and_caps_at_five():
    text = (
        "Is the Earth round? I think this is wonderful. "
        "Earth is the third planet from the Sun. "
        "The Moon orbits Earth. Mars has two moons. "
        "Jupiter has 95 known moons. Saturn has rings. "
        "Uranus has 28 known moons."
    )

    claims = detector.extract_claims(text)

    assert len(claims) == 5
    assert all(not claim.endswith("?") for claim in claims)
    assert not any("I think" in claim for claim in claims)
    assert claims[-1] == "Saturn has rings."
    assert "Uranus has 28 known moons." not in claims


def test_wikipedia_retrieval_is_cached_and_returns_ranked_sentences(monkeypatch):
    calls = []

    class Response:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        params = kwargs["params"]
        if params.get("list") == "search":
            return Response({"query": {"search": [
                {"title": "First", "pageid": 1},
                {"title": "Second", "pageid": 2},
                {"title": "Third", "pageid": 3},
            ]}})
        return Response({"query": {"pages": {
            "3": {"title": "Third", "pageid": 3, "fullurl": "https://en.wikipedia.org/wiki/Third",
                  "extract": "Earth facts include the third passage about the planet Earth."},
            "1": {"title": "First", "pageid": 1, "fullurl": "https://en.wikipedia.org/wiki/First",
                  "extract": "Earth facts include the first passage about the planet Earth."},
            "2": {"title": "Second", "pageid": 2, "fullurl": "https://en.wikipedia.org/wiki/Second",
                  "extract": "Earth facts include the second passage about the planet Earth."},
        }}})

    detector._cached_wikipedia.cache_clear()
    detector._cached_wikipedia_search.cache_clear()
    detector._cached_wikipedia_page_extracts.cache_clear()
    monkeypatch.setattr(detector.httpx, "get", fake_get)

    first = detector._cached_wikipedia("Earth facts")
    second = detector._cached_wikipedia("Earth facts")

    assert first == second
    assert [item[0] for item in first] == ["First", "Second", "Third"]
    assert len(calls) == 2
    assert all(call[1]["timeout"] == detector.SOURCE_TIMEOUT for call in calls)


def test_wikipedia_query_uses_entities_and_key_terms_not_full_claim():
    claim = (
        "The Eiffel Tower (completed in 1889) is 330 meters tall, "
        "weighs 10,100 tons, and serves as a broadcast tower."
    )

    query = detector._build_retrieval_query(claim)

    assert "Eiffel Tower" in query
    assert "1889" in query
    assert "completed" not in query
    assert "weighs" not in query
    assert "serves" not in query
    assert len(query) < len(claim)
    assert query != claim


def test_compound_claim_splits_parenthetical_dates_and_numeric_facts():
    claims = detector.extract_claims(
        "The Eiffel Tower (completed in 1889) is 330 meters tall, "
        "weighs 10,100 tons, and serves as a broadcast tower."
    )

    assert len(claims) == 4
    assert any("completed in 1889" in claim for claim in claims)
    assert any("330 meters tall" in claim for claim in claims)
    assert any("10,100 tons" in claim for claim in claims)
    assert any("serves as a broadcast tower" in claim for claim in claims)


def test_wikipedia_retries_entity_only_query_when_first_search_is_empty(monkeypatch):
    searches = []

    def search(query):
        searches.append(query)
        if query != "Eiffel Tower":
            return ()
        return (("Eiffel Tower", "https://en.wikipedia.org/?curid=1", "1"),)

    monkeypatch.setattr(detector, "_cached_wikipedia_search", search)
    monkeypatch.setattr(detector, "_cached_wikipedia_page_extracts", lambda _ids: ((
        "1",
        "Eiffel Tower",
        "https://en.wikipedia.org/wiki/Eiffel_Tower",
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
    ),))

    detector._cached_wikipedia.cache_clear()
    evidence = detector._cached_wikipedia("The Eiffel Tower is 330 meters tall.")

    assert len(searches) == 2
    assert searches[0] != "Eiffel Tower"
    assert searches[1] == "Eiffel Tower"
    assert evidence[0][0] == "Eiffel Tower"
    assert evidence[0][2] == "The Eiffel Tower is a wrought-iron lattice tower in Paris, France."


def test_normalize_claim_strips_honorific_resolves_name_and_fixes_grammar(monkeypatch):
    searches = []

    def search(name):
        searches.append(name)
        return (("Narendra Modi", "https://en.wikipedia.org/?curid=1"),)

    monkeypatch.setattr(detector, "_cached_wikipedia_search", search)

    normalized = detector.normalize_claim("PM Modi Ji have died.")

    assert normalized == "Narendra Modi has died."
    assert searches == ["PM Modi"]


def test_gdelt_news_search_is_cached_and_uses_one_week_timeout(monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"articles": [{
                "title": "Latest report",
                "url": "https://news.example/latest",
                "domain": "news.example",
                "seendate": "20261215T120000Z",
            }]}

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    detector._cached_gdelt_news.cache_clear()
    monkeypatch.setattr(detector.httpx, "get", fake_get)

    first = detector._cached_gdelt_news('"Narendra Modi"')
    second = detector._cached_gdelt_news('"Narendra Modi"')

    assert first == second
    assert first[0] == (
        "Latest report", "https://news.example/latest", "news.example",
        "20261215T120000Z",
    )
    assert calls[0][1]["params"]["mode"] == "artlist"
    assert calls[0][1]["params"]["timespan"] == "1week"
    assert calls[0][1]["params"]["sort"] == "datedesc"
    assert calls[0][1]["timeout"] == detector.SOURCE_TIMEOUT
    assert len(calls) == 1


def test_evidence_retrieval_combines_gdelt_fact_checks_and_wikipedia(monkeypatch):
    monkeypatch.setattr(detector, "FACTCHECK_KEY", "test-key")
    monkeypatch.setattr(
        detector,
        "_cached_fact_checks",
        lambda _claim: ((
            "Claim", "Fact Check Publisher", "False", "https://factcheck.example/",
            "Fact check passage",
        ),),
    )
    monkeypatch.setattr(
        detector,
        "_cached_wikipedia",
        lambda _claim: ((
            "Example",
            "https://en.wikipedia.org/?curid=1",
            "Wikipedia passage",
        ),),
    )
    monkeypatch.setattr(
        detector,
        "_cached_gdelt_news",
        lambda _query: ((
            "Recent news headline",
            "https://news.example/article",
            "news.example",
            "20261215T120000Z",
        ),),
    )

    evidence = detector._retrieve_evidence("Example claim")

    assert [item["source"] for item in evidence] == [
        "GDELT: news.example", "Fact Check Publisher", "Wikipedia: Example",
    ]
    assert evidence[0]["snippet"] == "Recent news headline"


def test_google_fact_check_lookup_is_cached_and_returns_review_metadata(monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"claims": [{
                "text": "Test claim",
                "claimReview": [{
                    "publisher": {"name": "Example Review"},
                    "textualRating": "True",
                    "url": "https://example.test/review",
                }],
            }]}

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    detector._cached_fact_checks.cache_clear()
    monkeypatch.setattr(detector, "FACTCHECK_KEY", "test-key")
    monkeypatch.setattr(detector.httpx, "get", fake_get)

    first = detector._cached_fact_checks("Test claim")
    second = detector._cached_fact_checks("Test claim")

    assert first == second
    assert first[0][:4] == (
        "Test claim", "Example Review", "True", "https://example.test/review"
    )
    assert calls[0][1]["params"]["key"] == "test-key"
    assert calls[0][1]["timeout"] == detector.SOURCE_TIMEOUT
    assert len(calls) == 1


def test_source_failure_is_logged_as_no_evidence(monkeypatch):
    def fail(_claim):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(detector, "FACTCHECK_KEY", None)
    monkeypatch.setattr(detector, "_cached_gdelt_news", lambda _query: ())
    monkeypatch.setattr(detector, "_cached_wikipedia", fail)

    evidence = detector._retrieve_evidence("A checkable claim")
    assert evidence == []
    assert evidence.source_error


def test_source_timeout_produces_explicit_no_evidence_status(monkeypatch, caplog):
    def fail(_claim):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(detector, "FACTCHECK_KEY", None)
    monkeypatch.setattr(detector, "_cached_gdelt_news", lambda _query: ())
    monkeypatch.setattr(detector, "_cached_wikipedia", fail)
    monkeypatch.setattr(detector, "_cached_wikipedia_search", lambda _query: ())

    result = detector._verify_claim("The Eiffel Tower is 330 meters tall.")

    assert result["evidence_status"] == "none"
    assert result["evidence_reason"] == "source_error"
    assert result["evidence"] == []
    assert "Wikipedia retrieval failed" in caplog.text


def test_gdelt_failure_is_reported_as_unavailable(monkeypatch):
    def fail(_query):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(detector, "_cached_gdelt_news", fail)

    assert detector._gdelt_news("A recent claim") is None


def test_verify_claim_uses_mocked_nli_and_returns_evidence_stance(monkeypatch):
    monkeypatch.setattr(detector, "_retrieve_evidence", lambda _claim: [{
        "source": "Wikipedia: Example",
        "url": "https://example.test/",
        "snippet": "The example fact is documented here.",
    }])
    model_calls = []

    def mocked_nli(premise, hypothesis):
        model_calls.append((premise, hypothesis))
        return "SUPPORTS", 0.91

    monkeypatch.setattr(detector, "_classify_stance", mocked_nli)

    result = detector._verify_claim("The example fact is documented.")

    assert result["label"] == "SUPPORTS"
    assert result["confidence"] == 0.91
    assert result["evidence"] == [{
        "source": "Wikipedia: Example",
        "url": "https://example.test/",
        "snippet": "The example fact is documented here.",
        "stance": "SUPPORTS",
    }]
    assert result["evidence_status"] == "supporting"
    assert model_calls == [("The example fact is documented here.", "The example fact is documented.")]


def test_neutral_evidence_is_retained_for_inspection(monkeypatch):
    monkeypatch.setattr(detector, "_retrieve_evidence", lambda _claim: [{
        "source": "Wikipedia: Example",
        "url": "https://example.test/",
        "snippet": "A neutral passage about the subject.",
    }])
    monkeypatch.setattr(
        detector, "_classify_stance", lambda _premise, _hypothesis: ("NOT ENOUGH INFO", 0.72)
    )

    result = detector._verify_claim("The museum is open every day.")

    assert result["label"] == "NOT ENOUGH INFO"
    assert result["evidence_status"] == "neutral"
    assert result["evidence"][0]["stance"] == "NOT ENOUGH INFO"
    assert result["evidence"][0]["snippet"] == "A neutral passage about the subject."


def test_unreported_extraordinary_claim_is_unconfirmed_with_reason(monkeypatch):
    monkeypatch.setattr(
        detector,
        "_cached_wikipedia_search",
        lambda _name: (("Narendra Modi", "https://en.wikipedia.org/?curid=1"),),
    )
    monkeypatch.setattr(detector, "_cached_wikipedia", lambda _claim: ())
    monkeypatch.setattr(detector, "FACTCHECK_KEY", None)

    def news_search(query):
        is_entity_query = query == '"Narendra Modi"'
        headline = "Narendra Modi meets regional leaders" if is_entity_query else "Recent India political update"
        return ((
            headline,
            f"https://news.example/{'entity' if is_entity_query else 'claim'}",
            "news.example",
            "20261215T120000Z",
        ),)

    monkeypatch.setattr(detector, "_cached_gdelt_news", news_search)
    monkeypatch.setattr(
        detector,
        "_classify_stance",
        lambda _premise, _hypothesis: ("NOT ENOUGH INFO", 0.72),
    )

    result = detector._verify_claim("PM Modi Ji have died.")

    assert result["normalized_claim"] == "Narendra Modi has died."
    assert result["label"] == "UNCONFIRMED"
    assert result["reason"] == "no credible reports found"
    assert result["evidence"][0]["stance"] == "NOT ENOUGH INFO"
    assert any("meets regional leaders" in item["snippet"] for item in result["evidence"])


def test_extraordinary_claim_is_not_marked_unconfirmed_when_news_reports_event(monkeypatch):
    monkeypatch.setattr(
        detector,
        "_cached_wikipedia_search",
        lambda _name: (("Narendra Modi", "https://en.wikipedia.org/?curid=1"),),
    )
    monkeypatch.setattr(detector, "_cached_wikipedia", lambda _claim: ())
    monkeypatch.setattr(detector, "FACTCHECK_KEY", None)
    monkeypatch.setattr(
        detector,
        "_cached_gdelt_news",
        lambda _query: ((
            "Narendra Modi death reports are confirmed",
            "https://news.example/report",
            "news.example",
            "20261215T120000Z",
        ),),
    )
    monkeypatch.setattr(
        detector,
        "_classify_stance",
        lambda _premise, _hypothesis: ("SUPPORTS", 0.91),
    )

    result = detector._verify_claim("PM Modi has died.")

    assert result["label"] == "SUPPORTS"
    assert "reason" not in result


def test_nli_model_uses_evidence_as_premise_and_claim_as_hypothesis(monkeypatch):
    model_calls = []

    class FakeModel:
        config = type("Config", (), {"id2label": {0: "entailment", 1: "neutral", 2: "contradiction"}})()

    class FakeClassifier:
        model = FakeModel()

        def __call__(self, inputs, **kwargs):
            model_calls.append((inputs, kwargs))
            return [
                {"label": "LABEL_0", "score": 0.82},
                {"label": "LABEL_1", "score": 0.12},
                {"label": "LABEL_2", "score": 0.06},
            ]

    monkeypatch.setattr(detector, "_nli_classifier", lambda: FakeClassifier())

    assert detector._classify_stance("Evidence premise", "Claim hypothesis") == ("SUPPORTS", 0.82)
    assert model_calls[0][0] == {"text": "Evidence premise", "text_pair": "Claim hypothesis"}


def test_style_input_matches_model_card_title_content_format(monkeypatch):
    classifier_calls = []

    class FakeClassifier:
        def __call__(self, texts, **kwargs):
            classifier_calls.append((texts, kwargs))
            return [{"label": "FAKE", "score": 0.84}]

    monkeypatch.setattr(detector, "_style_classifier", lambda: FakeClassifier())

    assert detector._fake_probs([
        "A headline.\nArticle first sentence. Article second sentence."
    ]) == [0.84]
    assert classifier_calls[0][0] == [
        "<title> A headline. <content> Article first sentence. Article second sentence. <end>"
    ]
    assert classifier_calls[0][1] == {
        "truncation": True,
        "max_length": 512,
        "padding": "max_length",
        "batch_size": 8,
    }
    assert detector._format_style_input("One sentence only.") == (
        "<title>  <content> One sentence only. <end>"
    )


def test_analyze_does_not_run_style_model_for_short_inputs(monkeypatch):
    def fail_if_called(_texts):
        pytest.fail("the style classifier must not run for fewer than 60 words")

    monkeypatch.setattr(detector, "_fake_probs", fail_if_called)
    monkeypatch.setattr(detector, "_verify_claim", lambda _claim: {
        "claim": "Short text",
        "label": "NOT ENOUGH INFO",
        "confidence": 0.0,
        "evidence": [],
    })
    monkeypatch.setattr(detector, "_legacy_fact_checks", lambda _claims: [])

    text = "The museum is open every day " + "word " * 53
    assert len(text.split()) == 59

    result = detector.analyze(text)

    assert "style_risk" not in result
    assert result["verdict"] == "Not evaluated"
    assert result["probability"] == 0.5
    assert result["confidence"] is None
    assert all(segment["s"] is None for segment in result["segments"])


def test_analyze_runs_style_model_at_exactly_60_words(monkeypatch):
    text = "The museum is open every day " + "word " * 54
    assert len(text.split()) == 60
    calls = []

    def style_probs(texts):
        calls.append(texts)
        return [0.84] * len(texts)

    monkeypatch.setattr(detector, "_fake_probs", style_probs)
    monkeypatch.setattr(detector, "_verify_claim", lambda _claim: {
        "claim": "The museum is open every day",
        "label": "NOT ENOUGH INFO",
        "confidence": 0.0,
        "evidence": [],
    })
    monkeypatch.setattr(detector, "_legacy_fact_checks", lambda _claims: [])

    result = detector.analyze(text)

    assert calls == [[text]]
    assert result["style_risk"] == 0.84
    assert result["probability"] == 0.84


def test_analyze_keeps_unmatched_claims_unverified_and_preserves_style_fields(monkeypatch):
    text = "The museum is open every day " + "word " * 54
    monkeypatch.setattr(detector, "_fake_probs", lambda texts: [0.27] * len(texts))
    monkeypatch.setattr(detector, "_retrieve_evidence", lambda _claim: [])
    monkeypatch.setattr(detector, "_legacy_fact_checks", lambda _claims: [])

    result = detector.analyze(text)

    assert result["overall_verdict"] == "Not enough evidence"
    assert result["claims"][0]["label"] == "NOT ENOUGH INFO"
    assert result["claims"][0]["confidence"] == 0.0
    assert result["claims"][0]["evidence_status"] == "none"
    assert result["claims"][0]["evidence_reason"] == "no_match"
    assert result["claims"][0]["evidence"] == []
    assert result["style_risk"] == result["probability"] == 0.27
    assert result["verdict"] == "Likely real"
    assert {"segments", "fact_checks", "debunked", "confidence"} <= result.keys()


def test_overall_verdict_aggregates_supported_and_refuted_claims():
    assert detector._overall_verdict([
        {"label": "SUPPORTS"}, {"label": "SUPPORTS"},
    ]) == "Mostly supported"
    assert detector._overall_verdict([
        {"label": "SUPPORTS"}, {"label": "SUPPORTS"},
        {"label": "SUPPORTS"}, {"label": "SUPPORTS"},
        {"label": "REFUTES"},
    ]) == "Mostly supported"
    assert detector._overall_verdict([
        {"label": "REFUTES"},
    ]) == "Mostly refuted"
    assert detector._overall_verdict([
        {"label": "SUPPORTS"}, {"label": "REFUTES"},
    ]) == "Mixed"
    assert detector._overall_verdict([
        {"label": "NOT ENOUGH INFO"},
    ]) == "Not enough evidence"


def test_fever_evaluation_reports_accuracy_and_three_class_macro_f1():
    accuracy, macro_f1 = score_predictions(
        ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"],
        ["SUPPORTS", "SUPPORTS", "NOT ENOUGH INFO"],
    )

    assert accuracy == 2 / 3
    assert macro_f1 == pytest.approx(5 / 9)


@pytest.mark.skipif(
    os.getenv("RUN_REAL_MODELS") != "1",
    reason="set RUN_REAL_MODELS=1 to download and run the real Hugging Face models",
)
def test_real_model_verification_smoke():
    result = detector.analyze("The Eiffel Tower is located in Paris.")
    stance, confidence = detector._classify_stance(
        "The Eiffel Tower is in Paris, France.",
        "The Eiffel Tower is located in Paris.",
    )
    style_risk = detector._fake_probs([
        "The Eiffel Tower is located in Paris. " + "It is a landmark visited by travelers from around the world. " * 6
    ])[0]

    assert result["claims"]
    assert result["overall_verdict"] in {
        "Mostly supported", "Mixed", "Mostly refuted", "Not enough evidence",
    }
    assert "style_risk" not in result
    assert 0 <= style_risk <= 1
    assert stance == "SUPPORTS"
    assert 0 <= confidence <= 1
