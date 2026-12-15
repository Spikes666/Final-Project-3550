"""Suggest free, directly-downloadable datasets based on pasted Reddit
links/text, by matching keyword tags against a small curated catalog.

Deliberately does not read browser history: there is no way for a server-
side app to do that, and building something that reached into local
browser files to fake it would be spyware. Instead this works off whatever
the user pastes in (a Reddit URL, a quote, or both).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests

REDDIT_HOSTS = {"reddit.com", "www.reddit.com", "old.reddit.com", "redd.it"}
REQUEST_TIMEOUT_SECONDS = 6
USER_AGENT = "DataLens/1.0 (+dataset discovery; fetches only the page title)"

URL_PATTERN = re.compile(r"https?://\S+")
TITLE_PATTERN = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class DatasetSuggestion:
    name: str
    description: str
    tags: tuple[str, ...]
    download_url: str
    source_url: str
    file_type: str


# A small, hand-picked catalog of free, no-login, directly-downloadable
# datasets. Each entry's download_url should be loadable straight into
# pandas (datalens.loading.load_dataframe_from_url) — no API key, no
# click-through form. source_url is where to get it manually if the
# direct link ever goes stale.
CATALOG: tuple[DatasetSuggestion, ...] = (
    DatasetSuggestion(
        name="NOAA IBTrACS — Global Tropical Cyclone Tracks (last 3 years)",
        description=(
            "Best-track position, maximum wind speed, and pressure for every tropical "
            "cyclone worldwide, reported every 6 hours — enough to compare a storm's "
            "observed track against modeled forecasts, or compare storms to each other."
        ),
        tags=(
            "hurricane", "tropical storm", "tropical cyclone", "typhoon", "cyclone",
            "storm track", "wind speed", "landfall", "weather model", "meteorology",
            "meteorological", "storm surge",
        ),
        download_url="https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/csv/ibtracs.last3years.list.v04r00.csv",
        source_url="https://www.ncei.noaa.gov/products/international-best-track-archive",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="FRED — US Unemployment Rate",
        description="Monthly US unemployment rate since 1948, the standard series for labor-market and recession analysis.",
        tags=("unemployment", "jobs", "labor market", "economy", "recession", "job market"),
        download_url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE",
        source_url="https://fred.stlouisfed.org/series/UNRATE",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="FRED — US Consumer Price Index (Inflation)",
        description="Monthly US CPI since 1947 — the standard measure of inflation and cost-of-living change.",
        tags=("inflation", "cpi", "consumer prices", "cost of living", "economy"),
        download_url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL",
        source_url="https://fred.stlouisfed.org/series/CPIAUCSL",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="Our World in Data — COVID-19",
        description="Daily COVID-19 cases, deaths, testing, and vaccination data for every country.",
        tags=("covid", "coronavirus", "pandemic", "vaccination", "vaccine", "public health"),
        download_url="https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv",
        source_url="https://github.com/owid/covid-19-data",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="Our World in Data — CO2 and Greenhouse Gas Emissions",
        description="Historical CO2 and greenhouse gas emissions by country, dating back to 1750.",
        tags=("co2", "carbon emissions", "climate change", "greenhouse gas", "global warming", "emissions"),
        download_url="https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
        source_url="https://github.com/owid/co2-data",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="Our World in Data — Energy Mix",
        description="Electricity generation and consumption by source (fossil fuels, nuclear, renewables) by country.",
        tags=("energy", "electricity", "renewable", "fossil fuel", "solar", "wind power", "oil", "coal", "nuclear"),
        download_url="https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
        source_url="https://github.com/owid/energy-data",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="FiveThirtyEight — NBA Elo Ratings",
        description="Elo rating and game result for every NBA/ABA game since the league's founding.",
        tags=("nba", "basketball", "sports", "elo rating", "team performance"),
        download_url="https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv",
        source_url="https://github.com/fivethirtyeight/data/tree/master/nba-elo",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="FiveThirtyEight — Airline Safety",
        description="Fatal accidents and fatalities by airline, comparing two time periods.",
        tags=("airline", "aviation", "flight safety", "plane crash", "air travel"),
        download_url="https://raw.githubusercontent.com/fivethirtyeight/data/master/airline-safety/airline-safety.csv",
        source_url="https://github.com/fivethirtyeight/data/tree/master/airline-safety",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="FiveThirtyEight — College Majors",
        description="Employment, salary, and gender breakdown by undergraduate major.",
        tags=("college", "education", "majors", "salary", "employment", "student debt"),
        download_url="https://raw.githubusercontent.com/fivethirtyeight/data/master/college-majors/recent-grads.csv",
        source_url="https://github.com/fivethirtyeight/data/tree/master/college-majors",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="FiveThirtyEight — Bechdel Test Movies",
        description="Bechdel test results and box-office/budget data for thousands of films.",
        tags=("movies", "film", "bechdel test", "hollywood", "box office"),
        download_url="https://raw.githubusercontent.com/fivethirtyeight/data/master/bechdel/movies.csv",
        source_url="https://github.com/fivethirtyeight/data/tree/master/bechdel",
        file_type="csv",
    ),
    DatasetSuggestion(
        name="FiveThirtyEight — Marvel Comics Characters",
        description="Appearance counts, alignment, and demographics for thousands of Marvel comic characters.",
        tags=("comics", "superheroes", "marvel", "pop culture"),
        download_url="https://raw.githubusercontent.com/fivethirtyeight/data/master/comic-characters/marvel-wikia-data.csv",
        source_url="https://github.com/fivethirtyeight/data/tree/master/comic-characters",
        file_type="csv",
    ),
)


def extract_urls(text: str) -> list[str]:
    return URL_PATTERN.findall(text or "")


def is_reddit_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in REDDIT_HOSTS


def _words_from_slug(url: str) -> str:
    """Fall back to the words baked into a Reddit URL's slug, e.g.
    '/r/weather/comments/abc123/hurricane_dolly_forecast_track_discussion/'
    -> 'hurricane dolly forecast track discussion'. Used when fetching the
    live page title fails or is blocked.
    """
    segments = [s for s in urlparse(url).path.split("/") if s]
    skip = {"r", "comments"}
    words = []
    for segment in segments:
        if segment in skip or segment.isdigit():
            continue
        words.append(segment.replace("_", " ").replace("-", " "))
    return " ".join(words)


def fetch_reddit_title(url: str) -> tuple[str, bool]:
    """Return (text, fetched_live) for a Reddit URL: the live page title if
    reachable, otherwise the words from the URL's slug.
    """
    if not is_reddit_url(url):
        raise ValueError(f"'{url}' isn't a reddit.com link.")

    try:
        response = requests.get(
            url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        match = TITLE_PATTERN.search(response.text)
        if match:
            title = re.sub(r"\s+", " ", match.group(1)).strip()
            if title:
                return title, True
    except requests.RequestException:
        pass

    return _words_from_slug(url), False


@dataclass
class DiscoveryResult:
    corpus: str
    fetched_sources: list[tuple[str, str, bool]] = field(default_factory=list)  # (url, text, fetched_live)
    suggestions: list[tuple[DatasetSuggestion, tuple[str, ...]]] = field(default_factory=list)  # (entry, matched tags)


def discover(raw_input: str, catalog: tuple[DatasetSuggestion, ...] = CATALOG, limit: int = 6) -> DiscoveryResult:
    """Pull out any Reddit links in `raw_input`, resolve what they're about,
    and match the combined text against the dataset catalog.
    """
    result = DiscoveryResult(corpus=raw_input or "")

    for url in extract_urls(raw_input):
        if not is_reddit_url(url):
            continue
        text, fetched_live = fetch_reddit_title(url)
        result.fetched_sources.append((url, text, fetched_live))
        result.corpus += "\n" + text

    corpus_lower = result.corpus.lower()
    scored = []
    for entry in catalog:
        matched = tuple(tag for tag in entry.tags if tag in corpus_lower)
        if matched:
            scored.append((entry, matched))
    scored.sort(key=lambda pair: len(pair[1]), reverse=True)
    result.suggestions = scored[:limit]
    return result
