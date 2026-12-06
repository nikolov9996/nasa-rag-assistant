import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pydantic import BaseModel, SecretStr

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# llm = ChatOpenAI(
#     model=LLM_Settings.base_model,
#     use_responses_api=False,
#     base_url=OPENROUTER_BASE_URL,
#     api_key=SecretStr(OPENROUTER_API_KEY),
# )


class RawFile(BaseModel):
    parent: str
    doc_id: str
    content: str
    source_url: str


headers_to_split_on = [
    ("#", "title"),
    ("##", "section"),
    ("###", "subsection"),
    ("####", "topic"),
]


DATA_DIR = Path("crawler/data")


def load_markdown_files(data_dir: Path = DATA_DIR) -> list[RawFile]:

    files: list[RawFile] = []

    for path in data_dir.glob("*/*.md"):
        text = path.read_text(encoding="utf-8")
        title, header, body = text.split("\n\n", 2)

        source_line = header.split("\n", 1)[0]
        label, _, source_url = source_line.partition(":")
        source_url = source_url.strip()

        if label != "Source" or not source_url:
            raise ValueError(f"Missing Source URL in {path}")

        files.append(
            RawFile(
                parent=path.parent.name,
                doc_id=path.stem,
                source_url=source_url,
                content=f"{title}\n\n{body}",
            )
        )

    return files


def split_document(section: Document) -> list[Document]:
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=0)

    splitted_text = text_splitter.split_text(section.page_content)

    chunks: list[Document] = [
        Document(
            page_content=chunk,
            metadata={**section.metadata.copy(), "part_index": part_index},
        )
        for part_index, chunk in enumerate(splitted_text)
    ]

    return chunks


def prepare_chunks(data_dir: Path = DATA_DIR) -> list[Document]:
    chunks: list[Document] = []
    chunk_size = 600

    documents = load_markdown_files(data_dir)

    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=0
    )

    for raw_file in documents:
        chunk_index = 0

        splitted_doc = markdown_splitter.split_text(raw_file.content)
        for section in splitted_doc:
            section.metadata["source_url"] = raw_file.source_url
            section.metadata["parent"] = raw_file.parent.lower()
            section.metadata["doc_id"] = raw_file.doc_id.lower()

            pieces: list[Document]

            if len(section.page_content) <= chunk_size:
                pieces = [section]
            else:
                pieces = text_splitter.split_documents([section])

            for piece in pieces:
                parent = piece.metadata["parent"]
                doc_id = piece.metadata["doc_id"]

                key = f"nasa-assistant/{parent}/{doc_id}/{chunk_index}"

                piece.metadata["chunk_index"] = chunk_index
                piece.id = str(uuid5(NAMESPACE_URL, key))
                chunks.append(piece)
                chunk_index += 1

    return chunks


def save_to_qdrant(chunks: list[Document]):

    embeddings = OpenAIEmbeddings(
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        base_url=os.getenv("OPENROUTER_BASE_URL"),
        model=str(os.getenv("EMBEDDING_MODEL")),
        check_embedding_ctx_length=False,
    )

    try:
        QdrantVectorStore.from_documents(
            chunks,
            embeddings,
            url=os.getenv("QDRANT_ENDPOINT"),
            prefer_grpc=True,
            api_key=os.getenv("QDRANT_API_KEY"),
            collection_name="nasa-base",
        )
    except (OSError, RuntimeError, ValueError) as err:
        print(err)
        raise ValueError(err)


def ingest():
    chunks = prepare_chunks()
    save_to_qdrant(chunks)


if __name__ == "__main__":
    ingest()
