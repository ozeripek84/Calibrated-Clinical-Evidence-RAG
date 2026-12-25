"""A small 8-bit model on the CPU that turns texts into vectors."""

from functools import lru_cache

import numpy as np

from calibrated_clinical_evidence_rag import config

REPO, REVISION = "Xenova/bge-small-en-v1.5", "ea104dacec62c0de699686887e3f920caeb4f3e3"
FILES = ("tokenizer.json", "onnx/model_int8.onnx")


class Onnx:
    """One text at a time: in a batch, the numbers of an int8 model depend on the neighbours."""

    def __init__(self) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        folder = config.MODELS / REPO.split("/")[1]
        for name in FILES:
            if not (folder / name).exists():
                hf_hub_download(REPO, name, revision=REVISION, local_dir=folder)
        self.tokenizer = Tokenizer.from_file(str(folder / FILES[0]))
        self.tokenizer.enable_truncation(512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(folder / FILES[1]), options, providers=["CPUExecutionProvider"]
        )

    def run(self, text: str) -> np.ndarray:
        tokens = self.tokenizer.encode(text)
        feed = {
            "input_ids": tokens.ids,
            "attention_mask": tokens.attention_mask,
            "token_type_ids": tokens.type_ids,
        }
        feed = {name: np.array([ids], dtype=np.int64) for name, ids in feed.items()}
        return self.session.run(None, feed)[0][0]


@lru_cache(maxsize=1)
def model() -> Onnx:
    return Onnx()


def embed(text: str, query: bool = False) -> np.ndarray:
    if query:
        text = f"Represent this sentence for searching relevant passages: {text}"
    first = model().run(text)[0]
    return first / np.linalg.norm(first)
