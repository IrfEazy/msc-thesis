"""The corpus artifact is bound to the raw texts of all corpus rows: run the real loading cells on synthetic data."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from notebooks import embeddings as em

IDS = ["b", "a", "d", "c"]  # train b, a; test d, c
TEXTS = ["one", "two", "three", "four"]


def loading_cell(notebook):
    cells = json.loads((Path("notebooks") / notebook).read_text())["cells"]
    (source,) = [s for c in cells if c["cell_type"] == "code"
                 for s in ["".join(c["source"])] if 'embeddings.artifact_name("corpus", name)' in s]
    return source


class NotebookLoading(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        meta = {"corpus": "corpus", "embedder": {}, "fingerprint": {"kind": "file", "sha256": "0" * 64},
                "texts_sha256": em.texts_sha256(IDS, TEXTS), "device": "n/a", "non_production": False}
        em.write_artifact(self.dir, em.artifact_name("corpus", "E"), IDS, np.ones((4, 2), np.float32), meta)

    def run_cell(self, notebook, texts):
        full = pd.DataFrame({"_id": IDS, "text": texts})
        ns = {"embeddings": em, "EMBEDDINGS_DIR": self.dir, "EMBEDDER_NAMES": ["E"], "SHARD": ["E"], "STAGE": "all",
              "ALLOW_UNRESOLVED": False, "full": full, "COLS": {"id": "_id", "text": "text"},
              "CORPUS_IDS": IDS, "MANIFEST_IDS": sorted(IDS), "S": SimpleNamespace(train_ids=IDS[:2])}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(loading_cell(notebook), ns)
        return ns["ARTS"]

    def test_cells(self):
        for notebook in ("filter.ipynb", "categorisation.ipynb"):
            with self.subTest(notebook):
                self.assertEqual(list(self.run_cell(notebook, TEXTS)), ["E"])
                for row in (0, 3):  # a train text, a test text
                    changed = [*TEXTS]
                    changed[row] = "edited"
                    with self.assertRaises(em.ArtifactMismatchError):
                        self.run_cell(notebook, changed)


if __name__ == "__main__":
    unittest.main()
