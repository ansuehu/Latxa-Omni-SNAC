import tempfile
import unittest
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk

from dataset_generation.hf_release import pack, prepare


def row(row_id, audio, snac):
    return {"id": row_id, "turns": [{"role": "user", "audio": audio, "text": "kaixo"},
                                    {"role": "assistant", "audio": "", "text": "kaixo!"}],
            "answer_snac": snac}


class HfReleaseTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out, dst = Path(tmp, "src"), Path(tmp, "out"), Path(tmp, "dst")
            (src / "q").mkdir(parents=True)
            (src / "q" / "a.flac").write_bytes(b"audio")
            np.save(src / "q" / "a.npy", np.arange(7))
            DatasetDict({"train": Dataset.from_list([
                row("kept", f"{src}/q/a.flac", f"{src}/q/a.npy"),
                row("external", "/data/aholab/x.wav", f"{src}/q/a.npy"),
            ])}).save_to_disk(str(src / "stage2"))

            old = pack.DATASETS, pack.AUDIO, prepare.DATASETS
            pack.DATASETS = prepare.DATASETS = {"stage2": "stage2"}
            pack.AUDIO = {"q": ["q"]}
            try:
                out.mkdir()
                pack.export_datasets(str(src), out)
                pack.pack_audio(str(src), out, 10**9, None)
                prepare.unpack(out, dst)
                prepare.write_datasets(out, dst, 1)
            finally:
                pack.DATASETS, pack.AUDIO, prepare.DATASETS = old

            data = load_from_disk(str(dst / "stage2"))["train"]
            self.assertEqual(data["id"], ["kept"])
            self.assertEqual(data[0]["turns"][0]["audio"], str(dst / "q" / "a.flac"))
            self.assertEqual(np.load(data[0]["answer_snac"]).tolist(), list(range(7)))


if __name__ == "__main__":
    unittest.main()
