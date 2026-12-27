"""Cleaning a website's About page must stay fast: a slow pattern blocks every visitor."""
import time

import article


def test_menus_and_short_links_are_removed_but_text_links_stay():
    html = ('<nav><a href="/">Satire</a></nav><a href="/x"><b>Satire</b> news</a>'
            '<p>We are <a href="/y">a satirical site and nothing here is true</a>.</p>')
    text = article._visible_text(article._without_menus(html))
    assert "a satirical site and nothing here is true" in text
    assert "Satire news" not in text and not text.strip().startswith("Satire")


def test_a_very_long_link_text_is_handled_quickly():
    html = "<a href='/'>" + "x" * 5000 + "<b>" * 2000 + "</a>" + "<a href='/'>" * 5000
    started = time.perf_counter()
    article._without_menus(html)
    assert time.perf_counter() - started < 1
