import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "collect_ecorner.py"
SPEC = importlib.util.spec_from_file_location("collect_ecorner", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_robots_wildcard_blocks_printable_transcript():
    text = """
    User-agent: *
    Crawl-delay: 30
    Disallow: /*/printable/print
    Allow: /av/
    """
    policy = MODULE.parse_robots(
        text,
        "ThesisResearchBot",
        "https://stvp.stanford.edu",
        "https://stvp.stanford.edu/robots.txt",
    )
    assert policy.crawl_delay == 30
    assert policy.can_fetch("https://stvp.stanford.edu/av/example")
    assert not policy.can_fetch("https://stvp.stanford.edu/node/123/printable/print")


def test_parse_episode_metadata():
    html = """
    <html><body>
      <h1>Example Founder - Building Carefully</h1>
      <div class="su-media-types"><div>Innovation</div></div>
      <div class="su-media-dek">A concise summary.</div>
      <div class="media-content related-person"><ul><li>
        <a href="/people/example">Ada Example</a>, Co-founder and CEO, ExampleCo
      </li></ul></div>
      <div class="su-media-date"><time datetime="2026-01-02T12:00:00Z">Jan 2</time></div>
      <div class="su-media-duration"><div>Duration</div><div>12:34</div></div>
      <div class="su-media-series"><div>Part of Series</div><div>ETL</div></div>
      <div class="su-media-season">9</div><div class="su-media-episode">2</div>
      <div class="node-stanford-media-su-media-audio-video">
        <iframe src="https://art19.com/example"></iframe>
      </div>
      <a href="/node/123/printable/print">Read Transcript</a>
    </body></html>
    """
    episode = MODULE.parse_episode(html, "https://stvp.stanford.edu/av/example")
    assert episode.source_title == "Example Founder - Building Carefully"
    assert episode.publication_date == "2026-01-02"
    assert episode.speaker_name == "Ada Example"
    assert episode.company_name == "ExampleCo"
    assert episode.founder_candidate == "Yes"
    assert episode.source_type == "Podcast"
    assert episode.transcript_url == "https://stvp.stanford.edu/node/123/printable/print"


def test_registry_is_compatible_with_template_columns():
    episode = MODULE.parse_episode(
        """
        <h1>Example</h1>
        <div class="media-content related-person"><li>
          <a>Ada Example</a>, Founder, ExampleCo
        </li></div>
        """,
        "https://stvp.stanford.edu/av/example",
    )
    row = MODULE.episode_to_registry(episode)
    assert list(row.keys()) == MODULE.SOURCE_REGISTRY_FIELDS
    assert row["founder_verified"] == "Yes"
    assert row["redistribution_allowed"] == "No"


def test_sitemap_and_url_scope():
    xml = b"""<?xml version="1.0"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://stvp.stanford.edu/av/example</loc></url>
      <url><loc>https://stvp.stanford.edu/news/example</loc></url>
    </urlset>
    """
    assert MODULE.sitemap_urls(xml) == [
        "https://stvp.stanford.edu/av/example",
        "https://stvp.stanford.edu/news/example",
    ]
    assert MODULE.is_episode_url("https://stvp.stanford.edu/av/example")
    assert not MODULE.is_episode_url("https://stvp.stanford.edu/news/example")
    assert not MODULE.is_episode_url("https://example.com/av/example")
