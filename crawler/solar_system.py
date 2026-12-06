"""Collect reviewed evergreen passages from NASA's Solar System overview."""

from static_facts import crawl


def main() -> int:
    return crawl(['solar-system'])


if __name__ == '__main__':
    raise SystemExit(main())
