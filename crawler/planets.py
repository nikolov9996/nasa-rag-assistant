"""Collect reviewed evergreen passages from the eight NASA planet fact pages."""

from static_facts import SOURCES, crawl


def main() -> int:
    return crawl([key for key, source in SOURCES.items() if source['collection'] == 'planets'])


if __name__ == '__main__':
    raise SystemExit(main())
