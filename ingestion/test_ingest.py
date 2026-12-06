import unittest
from pathlib import Path

from ingestion.ingest import prepare_chunks

FIXTURES = Path(__file__).with_name("fixtures")


class IngestionTests(unittest.TestCase):
    def test_asteroids_keeps_short_sections_and_splits_long_sections(self):
        chunks = prepare_chunks(FIXTURES)

        self.assertEqual(
            [chunk.metadata.get("section") for chunk in chunks],
            [
                None,
                "Introduction",
                "Introduction",
                "Composition",
                "Composition",
                "Composition",
                "Asteroid Classifications",
            ],
        )
        self.assertEqual(
            [chunk.metadata["chunk_index"] for chunk in chunks],
            list(range(len(chunks))),
        )

        for chunk in chunks:
            with self.subTest(chunk_index=chunk.metadata["chunk_index"]):
                self.assertTrue(0 < len(chunk.page_content) <= 600)
                self.assertEqual(chunk.metadata["title"], "Asteroid Facts")
                self.assertEqual(chunk.metadata["parent"], "small-bodies")
                self.assertEqual(chunk.metadata["doc_id"], "asteroids")
                self.assertEqual(
                    chunk.metadata["source_url"],
                    "https://science.nasa.gov/solar-system/asteroids/facts/",
                )

        markdown = (FIXTURES / "small-bodies" / "asteroids.md").read_text(
            encoding="utf-8"
        )
        _, _, body = markdown.split("\n\n", 2)
        lead, *named_sections = body.split("\n## ")
        expected_sections: dict[str | None, str] = {None: lead}
        for section in named_sections:
            heading, _, section_text = section.partition("\n")
            expected_sections[heading] = section_text

        for heading, source_text in expected_sections.items():
            with self.subTest(section=heading):
                reconstructed = " ".join(
                    chunk.page_content
                    for chunk in chunks
                    if chunk.metadata.get("section") == heading
                )
                self.assertEqual(reconstructed.split(), source_text.split())
