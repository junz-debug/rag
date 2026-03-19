from __future__ import annotations

from pathlib import Path
from typing import Iterable, Set

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .api import DeepResearchRAG


class _IngestHandler(FileSystemEventHandler):
    def __init__(self, rag: DeepResearchRAG, suffixes: Set[str]) -> None:
        self.rag = rag
        self.suffixes = {s.lower() for s in suffixes}

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        path = Path(str(event.src_path))
        if path.suffix.lower() not in self.suffixes:
            return
        self.rag.add_file(str(path))

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        path = Path(str(event.src_path))
        if path.suffix.lower() not in self.suffixes:
            return
        doc_id = str(path.resolve())
        self.rag.add_file(str(path), document_id=doc_id)


def start_watch(
    rag: DeepResearchRAG,
    target_dir: str,
    *,
    suffixes: Iterable[str] = (".pdf", ".txt", ".md", ".markdown"),
) -> Observer:
    observer = Observer()
    handler = _IngestHandler(rag=rag, suffixes=set(suffixes))
    observer.schedule(handler, target_dir, recursive=True)
    observer.start()
    return observer
