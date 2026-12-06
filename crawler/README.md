# NASA facts crawler

Independent scripts that collect reviewed NASA text for RAG. No FastAPI server,
embeddings, browser automation, or extra services are needed.

From the project root:

```sh
uv sync --locked
uv run crawl
```

This collects **17 documents**: the eight planets, Solar System overview, Sun,
Moon, Moon phases, eclipses, asteroids, comets, meteors/meteorites, and Pluto.
The eight new topics can also be collected separately:

```sh
uv run crawl --group topics
```

To collect the planets or Solar System overview separately, choose the group.

```sh
uv run crawl --group planets
uv run crawl --group overview
```

## Saved text

Each UTF-8 Markdown file contains a title, source URL, publisher, fetch timestamp,
and selected source passages with headings. Wording is retained with whitespace
normalized; numbered overview headings become `Overview` because some source
passages have intentionally been omitted.

```text
crawler/data/
  planets/             # Mercury through Neptune: 8 files
  solar-system/        # overview.md
  sun/                 # facts.md
  moon/                # facts.md, phases.md, eclipses.md
  small-bodies/        # asteroids.md, comets.md, meteors-meteorites.md
  dwarf-planets/       # pluto.md
```

**Use only `crawler/data/` as the RAG corpus.** Previous unfiltered files are
preserved in `crawler/archive/before-static-review/`; that archive must not be
indexed. The source-review configuration and tests are outside the data folder.

## What counts as static

The corpus contains evergreen explanations, approximate physical properties and
orbital averages, established historical facts, and qualified formation models.
For example, why phases happen, a planet's average distance, and how solar wind
works are suitable. General rise/set patterns are included; actual rise/set times
for a location and date are not.

The following are excluded:

- Current positions, distances, phase readouts, weather, and solar-cycle status.
- Event calendars, annual phase visualizations, and skywatching schedules.
- Counts/inventories of discovered moons, asteroids, comets, and meteorites.
- Active/planned mission status, monitoring operations, and current threat forecasts.
- Recent discoveries, changing storm measurements, records, and unresolved research status.
- Navigation, live widgets, media, news, and related-resource cards.

Science can be revised. `Static` means suitable as evergreen reference material,
not a guarantee that every scientific model or measurement will remain unchanged.
Dynamic questions are reserved for a future agent with web search; that agent
and routing logic have not been implemented yet.

## How the review is enforced

`reviewed_sources.json` records the approved source passages as SHA-256
fingerprints of their normalized text, paragraph/list type, and section context.
Each source also records what was excluded and why. These fingerprints enforce
an explicit passage review; they do not automatically decide whether text is static.

New unreviewed paragraphs are ignored, even when added inside an approved
section. If a selected passage changes, disappears, or becomes ambiguous, that
page fails and its previous reviewed file is preserved. Reworded headings can
also require review. Do not automatically regenerate the fingerprints: inspect
changed passages and their context before updating the review configuration.

Requests run sequentially with a one-second pause and a 30-second network
inactivity timeout. NASA's robots rules are checked before collection. HTTP,
extraction, or output errors produce a nonzero exit status. Successful files are
replaced atomically; rerunning does not create duplicate documents.

Run the offline regression checks:

```sh
uv run python -m unittest discover -s crawler -p 'test_*.py' -v
```

## Source and reuse

- [NASA Solar System](https://science.nasa.gov/solar-system/)
- [NASA Science robots rules](https://science.nasa.gov/robots.txt)
- [NASA content usage guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)

Credit NASA, observe third-party notices, and do not imply NASA endorsement.
Only text is collected. Fetch timestamps are provenance metadata, not scientific
facts or an indication that the documents contain live information.
