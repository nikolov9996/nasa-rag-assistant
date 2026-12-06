"""Collect explicitly reviewed, evergreen NASA passages as plain Markdown."""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / 'reviewed_sources.json').read_text(encoding='utf-8'))
SOURCES = MANIFEST['sources']
OUTPUT_DIR = ROOT / 'data'
USER_AGENT = 'NASAFactsCrawler/0.2 (educational RAG project)'
REMOVE = ', '.join([
    'script', 'style', 'nav', 'aside', 'footer', 'form', 'figure', 'iframe',
    '.hds-media', '.wp-block-nasa-blocks-secondary-navigation',
    '.wp-block-nasa-blocks-topic-cards', '.wp-block-nasa-blocks-content-lists',
    '.wp-block-nasa-blocks-listicle', '.wp-block-nasa-blocks-featured-video',
    '.wp-block-nasa-blocks-related-link', '.wp-block-nasa-blocks-news-automated',
    '.usa-article-scroll-wrapper', '.wp-block-nasa-blocks-meet-the',
])


def extract_blocks(html: str) -> tuple[str, list[dict]]:
    """Extract source paragraphs/list items with their section context."""
    soup = BeautifulSoup(html, 'html.parser')
    content = soup.select_one('main .entry-content')
    if content is None:
        raise ValueError('NASA article content was not found')
    for tag in content.select(REMOVE):
        tag.decompose()
    title = content.find('h1')
    if title is None:
        raise ValueError('NASA article title was not found')
    blocks = []
    sections = []
    started = False
    for tag in content.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li']):
        if tag is title:
            started = True
            continue
        if not started or tag.find_parent('li') is not None:
            continue
        text = ' '.join(tag.get_text(' ', strip=True).split())
        if not text:
            continue
        if tag.name.startswith('h'):
            level = int(tag.name[1])
            sections = [item for item in sections if item[0] < level]
            sections.append((level, text))
        else:
            blocks.append({'kind': tag.name, 'sections': list(sections), 'text': text})
    return ' '.join(title.get_text(' ', strip=True).split()), blocks


def fingerprint(block: dict) -> str:
    """Match wording AND section context; whitespace differences are harmless."""
    value = json.dumps(
        [block['kind'], block['sections'], block['text']],
        ensure_ascii=False, separators=(',', ':'),
    )
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def select_reviewed(html: str, source: dict) -> list[dict]:
    title, blocks = extract_blocks(html)
    if title != source['source_title']:
        raise ValueError(f"Expected article title: {source['source_title']}")
    matches = {}
    for block in blocks:
        matches.setdefault(fingerprint(block), []).append(block)
    selected = []
    for digest in source['passages']:
        found = matches.get(digest, [])
        if len(found) != 1:
            raise ValueError('Reviewed text changed or is missing/ambiguous; review required')
        selected.append(found[0])
    if not selected:
        raise ValueError('No reviewed passages configured')
    return selected


def render_facts(blocks: list[dict]) -> str:
    lines = []
    previous = []
    for block in blocks:
        sections = block['sections']
        common = 0
        while common < min(len(previous), len(sections)) and previous[common] == sections[common]:
            common += 1
        for level, heading in sections[common:]:
            # Removing some facts makes the source's numbered overview labels misleading.
            if heading in ('10 things', '3 Quick Facts'):
                heading = 'Overview'
            lines.append(f"{'#' * level} {heading}")
        lines.append(('- ' if block['kind'] == 'li' else '') + block['text'])
        previous = sections
    return '\n\n'.join(lines)


def crawl(keys: list[str], output_dir: Path = OUTPUT_DIR) -> int:
    failures = []
    with httpx.Client(follow_redirects=True, timeout=30, headers={'User-Agent': USER_AGENT}) as client:
        try:
            response = client.get('https://science.nasa.gov/robots.txt')
            if response.status_code != 404:
                response.raise_for_status()
            robots = RobotFileParser()
            robots.parse([] if response.status_code == 404 else response.text.splitlines())
        except httpx.HTTPError as error:
            print(f'Could not check NASA robots rules: {error}', file=sys.stderr)
            return 1
        for key in keys:
            source = SOURCES[key]
            try:
                if not robots.can_fetch(USER_AGENT, source['url']):
                    raise ValueError('Collection disallowed by NASA robots rules')
                time.sleep(1)
                response = client.get(source['url'])
                response.raise_for_status()
                facts = render_facts(select_reviewed(response.text, source))
                fetched = datetime.now(timezone.utc).isoformat(timespec='seconds')
                document = (
                    f"# {source['title']}\n\n"
                    f"Source: {response.url}\n"
                    f"Publisher: NASA\n"
                    f"Fetched (UTC): {fetched}\n"
                    f"Content: Reviewed evergreen passages\n\n"
                    f"{facts}\n"
                )
                destination = output_dir / source['output']
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix('.md.tmp')
                temporary.write_text(document, encoding='utf-8')
                temporary.replace(destination)
                print(f"Saved {key}: {len(facts.split()):,} words -> {destination}")
            except (httpx.HTTPError, ValueError, OSError) as error:
                failures.append(key)
                print(f'Failed {key}: {error}', file=sys.stderr)
    print(f'Saved {len(keys) - len(failures)}/{len(keys)} documents.')
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('all', 'planets', 'overview', 'topics'), default='all')
    args = parser.parse_args()
    keys = [key for key, source in SOURCES.items() if args.group == 'all' or source['collection'] == args.group]
    return crawl(keys)


if __name__ == '__main__':
    raise SystemExit(main())
