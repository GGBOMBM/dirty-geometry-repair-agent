"""Local BGE-M3 dense embeddings for mesh repair case search."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


DIMENSION = 1024
SUMMARY_VERSION = "repair-diagnosis-v2"


@dataclass(frozen=True)
class RagConfig:
    model_path: Path
    device: str = "auto"
    semantic_weight: float = .35
    python_executable: Path | None = None

    @classmethod
    def from_section(cls, section, config_path: Path):
        if not isinstance(section, dict):
            raise ValueError("[rag] must be a TOML table")
        enabled = section.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("[rag].enabled must be true or false")
        if not enabled:
            return None
        path = section.get("model_path", "models/bge-m3")
        device = section.get("device", "auto")
        weight = section.get("semantic_weight", .35)
        if not isinstance(path, str) or not path.strip():
            raise ValueError("[rag].model_path must be a local directory")
        if device not in ("auto", "cuda", "cpu"):
            raise ValueError("[rag].device must be auto, cuda, or cpu")
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("[rag].semantic_weight must be between 0 and 1")
        executable = section.get("python_executable", "")
        if not isinstance(executable, str):
            raise ValueError("[rag].python_executable must be a path")
        parent = config_path.resolve().parent
        return cls((parent / Path(path)).resolve(), device, float(weight),
                   (parent / executable).resolve() if executable else None)


def diagnosis_text(metrics: dict, analysis: dict | None) -> str:
    labels = (
        ("open_edges", "open boundary edges"), ("self_intersections", "intersecting face pairs"),
        ("reversed_edges", "inconsistent shared edge orientation"),
        ("nonmanifold_edges", "non-manifold edges"), ("degenerate_faces", "degenerate triangles"),
        ("duplicate_faces", "duplicate triangles"),
    )
    symptoms = [f"{label}: {metrics[key]}" for key, label in labels if metrics.get(key)]
    causes = sorted({(item["cause"].replace("_", " "), item["confidence"].replace("_", " "))
                     for item in (analysis or {}).get("findings", [])})
    root_causes = [f"{cause} ({confidence})" for cause, confidence in causes]
    boundaries = [
        f"{r['edge_count']} edges, {'closed loop' if r['closed_loop'] else 'branched or open chain'}"
        for r in (analysis or {}).get("regions", []) if r["kind"] == "boundary"
    ][:6]
    parts = ["Surface mesh repair diagnosis", "Defects: " + (", ".join(symptoms) or "none")]
    if root_causes:
        parts.append("Local causes: " + ", ".join(root_causes))
    if boundaries:
        parts.append("Boundary topology: " + "; ".join(boundaries))
    if (analysis or {}).get("seam_split_count"):
        parts.append(f"Near T-junction seams needing edge split: {analysis['seam_split_count']}")
    if (analysis or {}).get("sampled_intersections"):
        parts.append(f"Intersection sample: {analysis.get('same_component_pairs', 0)} pairs within one shell, "
                     f"{analysis.get('cross_component_pairs', 0)} pairs between distinct shells")
    return ". ".join(parts)


class BgeM3:
    def __init__(self, config: RagConfig):
        self.config = config
        self.model_id = None
        self.device = None
        self.error = None
        self.encoded = 0
        self.reranked = 0
        self.indexed = 0
        self.matches = []
        self._model = None
        self._vectors = {}

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        path = self.config.model_path
        weights = next((path / name for name in ("model.safetensors", "pytorch_model.bin")
                        if (path / name).is_file()), None)
        if weights is None:
            raise FileNotFoundError(f"BGE-M3 weights not found in {path}")
        device = "cuda" if self.config.device != "cpu" and torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 8))
        # Config and weight file identity keep differently versioned embeddings separate.
        stamp = weights.stat()
        signature = hashlib.sha256((path / "config.json").read_bytes())
        signature.update((path / "tokenizer.json").read_bytes())
        signature.update(f"{weights.name}:{stamp.st_size}:{stamp.st_mtime_ns}".encode())
        self.model_id = f"bge-m3:{SUMMARY_VERSION}:{signature.hexdigest()}"
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        model = AutoModel.from_pretrained(path, add_pooling_layer=False, local_files_only=True,
                                         trust_remote_code=False, weights_only=True)
        if getattr(model.config, "hidden_size", None) != DIMENSION:
            raise ValueError("BGE-M3 must produce 1024-dimensional embeddings")
        self._model = model.to(device).eval()
        self.device = device

    def _encode_local(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            self._load()
        batches = []
        for offset in range(0, len(texts), 8):
            inputs = self._tokenizer(texts[offset:offset + 8], padding=True, truncation=True,
                                     max_length=512, return_tensors="pt")
            inputs = {name: value.to(self.device) for name, value in inputs.items()}
            with self._torch.inference_mode():
                cls = self._model(**inputs).last_hidden_state[:, 0].float()
                dense = self._torch.nn.functional.normalize(cls, dim=1).cpu().numpy()
            batches.append(dense)
        return np.concatenate(batches)

    def _encode_in_worker(self, texts: list[str]) -> np.ndarray:
        result = subprocess.run(
            [str(self.config.python_executable), "-m", "storage.embedding"],
            cwd=Path(__file__).resolve().parents[1], timeout=180, capture_output=True,
            input=json.dumps({"model_path": str(self.config.model_path),
                              "device": self.config.device, "texts": texts}).encode("utf-8"),
        )
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[-1200:]
            raise RuntimeError(detail or f"BGE-M3 worker exited with {result.returncode}")
        reply = json.loads(result.stdout)
        if reply["error"]:
            raise RuntimeError(reply["error"])
        if self.model_id is not None and self.model_id != reply["model"]:
            raise RuntimeError("BGE-M3 checkpoint changed during the run")
        self.model_id, self.device = reply["model"], reply["device"]
        return np.asarray(reply["vectors"])

    def encode(self, texts: list[str]) -> np.ndarray | None:
        if not texts or self.error is not None:
            return None
        missing = list(dict.fromkeys(text for text in texts if text not in self._vectors))
        try:
            if missing:
                encode = self._encode_in_worker if self.config.python_executable else self._encode_local
                vectors = np.asarray(encode(missing), dtype="<f4")
                if vectors.shape != (len(missing), DIMENSION) or not np.isfinite(vectors).all():
                    raise ValueError("Invalid BGE-M3 embedding shape or values")
                self._vectors.update(zip(missing, vectors, strict=True))
                self.encoded += len(missing)
        except (OSError, ImportError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return None
        return np.stack([self._vectors[text] for text in texts])

    def report(self) -> dict:
        status = "fallback" if self.error else "active" if self.device else "idle"
        return {"status": status, "model": self.model_id, "device": self.device,
                "requested_device": self.config.device, "encoded": self.encoded,
                "indexed": self.indexed, "reranked": self.reranked, "matches": self.matches,
                "error": self.error}


def _worker_main():
    from contextlib import redirect_stdout

    request = json.load(sys.stdin.buffer)
    encoder = BgeM3(RagConfig(Path(request["model_path"]), request["device"]))
    with redirect_stdout(sys.stderr):
        vectors = encoder.encode(request["texts"])
    report = encoder.report()
    report["vectors"] = vectors.tolist() if vectors is not None else None
    print(json.dumps(report))


if __name__ == "__main__":
    _worker_main()
