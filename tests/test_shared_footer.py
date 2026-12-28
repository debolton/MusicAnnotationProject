from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined


TEMPLATES = Path(__file__).resolve().parents[1] / "app" / "templates"


class FooterParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_main = False
        self.main_ended = False
        self.site_footers = []
        self.footer_text = None

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.in_main = True
        if tag == "footer" and "site-footer" in dict(attrs).get("class", "").split():
            self.site_footers.append((self.in_main, self.main_ended, []))
            self.footer_text = self.site_footers[-1][2]

    def handle_endtag(self, tag):
        if tag == "main":
            self.in_main = False
            self.main_ended = True
        if tag == "footer":
            self.footer_text = None

    def handle_data(self, data):
        if self.footer_text is not None:
            self.footer_text.append(data.strip())


@pytest.mark.parametrize(
    ("name", "context"),
    [
        ("index.html", {}),
        ("a5_native_ui.html", {}),
        ("dataset_ingestion.html", {}),
        ("dataset_releases.html", {}),
        ("model_evaluation.html", {}),
        ("model_trainer.html", {}),
        ("paired_scan_ingestion.html", {"review": False}),
        ("paired_scan_ingestion.html", {"review": True}),
        ("pprint_training_ui.html", {}),
        ("training_library.html", {}),
    ],
)
def test_pages_render_one_shared_footer_after_main(name, context):
    env = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined)
    request = SimpleNamespace(url=SimpleNamespace(path="/"))
    html = env.get_template(name).render(request=request, **context)
    parser = FooterParser()
    parser.feed(html)

    assert len(parser.site_footers) == 1
    in_main, main_ended, text = parser.site_footers[0]
    assert not in_main
    assert main_ended
    assert "Music Library" in text
    assert "Human-supervised digital restoration" in text
    if name == "paired_scan_ingestion.html":
        assert "No automatic model promotion" in html
