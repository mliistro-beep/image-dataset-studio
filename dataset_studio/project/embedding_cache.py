# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Cache degli embedding delle immagini, unica per tutte le cartelle: ~/.cache/wd14_tagger/embeddings.sqlite.

La chiave è l'hash del file più il modello: un'immagine già vista (anche in un'altra cartella, o rinominata) non
si ricalcola, una modificata sì. I vettori si salvano in float16 (metà spazio; la precisione basta per
confrontarli). Una connessione va usata solo dal thread che la apre.
"""
import sqlite3
from typing import Dict, Iterable, Mapping

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (model, sha256)
)
"""
_QUERY_CHUNK = 500   # SQLite limita il numero di parametri di una query


class EmbeddingCache:
    def __init__(self, path: str):
        self._db = sqlite3.connect(path)
        with self._db:
            self._db.execute(_SCHEMA)

    def __enter__(self) -> "EmbeddingCache":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def get_many(self, model: str, hashes: Iterable[str]) -> Dict[str, np.ndarray]:
        hashes = list(hashes)
        found: Dict[str, np.ndarray] = {}
        for start in range(0, len(hashes), _QUERY_CHUNK):
            chunk = hashes[start:start + _QUERY_CHUNK]
            marks = ",".join("?" * len(chunk))
            rows = self._db.execute(
                f"SELECT sha256, vector FROM embeddings WHERE model = ? AND sha256 IN ({marks})", [model, *chunk])
            for sha, blob in rows:
                found[sha] = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
        return found

    def put_many(self, model: str, vectors: Mapping[str, np.ndarray]) -> None:
        rows = [(model, sha, np.asarray(v, dtype=np.float16).tobytes()) for sha, v in vectors.items()]
        with self._db:
            self._db.executemany("INSERT OR REPLACE INTO embeddings (model, sha256, vector) VALUES (?, ?, ?)", rows)
