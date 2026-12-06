"""Regression checks for keeping changing data out of the saved corpus."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx

import static_facts as crawler


HTML = '''<main><div class="entry-content">
<h1>Sample Facts</h1>
<p>Earth is a rocky planet.</p>
<h2>Orbit</h2><p>Planets orbit the Sun.</p>
<div class="wp-block-nasa-blocks-meet-the"><h3>Distance today</h3><p>123 miles</p></div>
</div></main>'''


def source():
    title, blocks = crawler.extract_blocks(HTML)
    return {
        'title': title,
        'source_title': title,
        'url': 'https://science.nasa.gov/sample/facts/',
        'output': 'sample.md',
        'passages': [crawler.fingerprint(block) for block in blocks],
    }


class StaticFactsTests(unittest.TestCase):
    def test_new_dynamic_paragraph_in_approved_section_is_not_saved(self):
        html = HTML.replace('</div></main>', '<p>Currently 999 moons; next launch tomorrow.</p></div></main>')
        result = crawler.render_facts(crawler.select_reviewed(html, source()))
        self.assertIn('Earth is a rocky planet.', result)
        self.assertIn('## Orbit', result)
        self.assertNotIn('999', result)
        self.assertNotIn('123 miles', result)

    def test_changed_reviewed_passage_requires_review(self):
        html = HTML.replace('Planets orbit the Sun.', 'Planets orbit the Sun. Current count: 999.')
        with self.assertRaisesRegex(ValueError, 'review required'):
            crawler.select_reviewed(html, source())

    def test_missing_or_duplicate_passage_requires_review(self):
        for html in (
            HTML.replace('<p>Planets orbit the Sun.</p>', ''),
            HTML.replace('<p>Planets orbit the Sun.</p>', '<p>Planets orbit the Sun.</p>' * 2),
        ):
            with self.subTest(html=html), self.assertRaises(ValueError):
                crawler.select_reviewed(html, source())

    def test_changed_section_or_wrong_page_is_rejected(self):
        for html in (HTML.replace('<h2>Orbit</h2>', '<h2>Current Missions</h2>'), HTML.replace('Sample Facts', 'Other Page')):
            with self.subTest(html=html), self.assertRaises(ValueError):
                crawler.select_reviewed(html, source())

    def test_whitespace_changes_do_not_require_review(self):
        html = HTML.replace('Earth is a rocky planet.', 'Earth\n is   a rocky planet.')
        self.assertEqual(len(crawler.select_reviewed(html, source())), 2)

    def test_download_failures_preserve_previous_output(self):
        for status, html in ((503, ''), (200, HTML.replace('Earth is a rocky planet.', 'Changed text.'))):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / 'sample.md'
                target.write_text('previous reviewed text')
                def handle(request):
                    if request.url.path == '/robots.txt':
                        return httpx.Response(200, text='User-agent: *\nAllow: /', request=request)
                    return httpx.Response(status, text=html, request=request)
                client = httpx.Client(transport=httpx.MockTransport(handle))
                with patch.dict(crawler.SOURCES, {'sample': source()}), patch.object(crawler.httpx, 'Client', return_value=client), patch.object(crawler.time, 'sleep'), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(crawler.crawl(['sample'], Path(directory)), 1)
                self.assertEqual(target.read_text(), 'previous reviewed text')

    def test_successful_download_replaces_output_with_reviewed_text(self):
        def handle(request):
            text = 'User-agent: *\nAllow: /' if request.url.path == '/robots.txt' else HTML
            return httpx.Response(200, text=text, request=request)
        client = httpx.Client(transport=httpx.MockTransport(handle))
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(crawler.SOURCES, {'sample': source()}), patch.object(crawler.httpx, 'Client', return_value=client), patch.object(crawler.time, 'sleep'), redirect_stdout(io.StringIO()):
                self.assertEqual(crawler.crawl(['sample'], Path(directory)), 0)
            text = (Path(directory) / 'sample.md').read_text()
            self.assertIn('Source: https://science.nasa.gov/sample/facts/', text)
            self.assertIn('Content: Reviewed evergreen passages', text)
            self.assertNotIn('123 miles', text)

    def test_robots_disallow_prevents_page_download(self):
        paths = []
        def handle(request):
            paths.append(request.url.path)
            return httpx.Response(200, text='User-agent: *\nDisallow: /', request=request)
        client = httpx.Client(transport=httpx.MockTransport(handle))
        with tempfile.TemporaryDirectory() as directory, patch.dict(crawler.SOURCES, {'sample': source()}), patch.object(crawler.httpx, 'Client', return_value=client), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(crawler.crawl(['sample'], Path(directory)), 1)
            self.assertEqual(paths, ['/robots.txt'])
            self.assertFalse((Path(directory) / 'sample.md').exists())


if __name__ == '__main__':
    unittest.main()
