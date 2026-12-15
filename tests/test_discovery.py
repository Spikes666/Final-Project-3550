from datalens.discovery import (
    CATALOG,
    discover,
    extract_urls,
    fetch_reddit_title,
    is_reddit_url,
)


def test_extract_urls_finds_links_amid_text():
    text = "saw this https://www.reddit.com/r/weather/comments/1/hurricane_dolly_track/ interesting"
    urls = extract_urls(text)
    assert urls == ["https://www.reddit.com/r/weather/comments/1/hurricane_dolly_track/"]


def test_is_reddit_url():
    assert is_reddit_url("https://www.reddit.com/r/foo")
    assert is_reddit_url("https://redd.it/abc123")
    assert not is_reddit_url("https://example.com/r/foo")


def test_fetch_reddit_title_falls_back_to_slug_when_unreachable(monkeypatch):
    import requests

    def fake_get(*args, **kwargs):
        raise requests.ConnectionError("blocked")

    monkeypatch.setattr(requests, "get", fake_get)

    text, fetched_live = fetch_reddit_title(
        "https://www.reddit.com/r/weather/comments/1/hurricane_dolly_track_comparison/"
    )

    assert fetched_live is False
    assert "weather hurricane dolly track comparison" == text


def test_fetch_reddit_title_rejects_non_reddit_url():
    try:
        fetch_reddit_title("https://example.com/not-reddit")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_discover_matches_hurricane_topic_to_noaa_catalog_entry():
    result = discover("I read a reddit thread about Hurricane Dolly and how weather models tracked it")

    assert result.suggestions, "expected at least one suggested dataset"
    top_entry, matched_tags = result.suggestions[0]
    assert "NOAA IBTrACS" in top_entry.name
    assert "hurricane" in matched_tags


def test_discover_follows_reddit_links_when_fetch_fails(monkeypatch):
    import requests

    def fake_get(*args, **kwargs):
        raise requests.ConnectionError("blocked in this environment")

    monkeypatch.setattr(requests, "get", fake_get)

    result = discover("https://www.reddit.com/r/covid19/comments/1/covid_vaccination_rates_by_country/")

    assert result.fetched_sources
    assert result.suggestions
    assert any("COVID" in entry.name for entry, _ in result.suggestions)


def test_catalog_entries_have_direct_csv_download_urls():
    for entry in CATALOG:
        assert entry.download_url.startswith("https://")
        assert entry.source_url.startswith("https://")
        assert entry.tags
