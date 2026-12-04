"""Reuse a Hugging Face tokenizer JSON without learning new vocabulary IDs."""

import json
import hashlib
from pathlib import Path
import shutil


def ensure_tokenizer(settings):
    path = Path(settings["path"])
    if "repo_id" not in settings:
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer is missing: {path}")
        return path
    provenance = path.with_suffix(".source.json")
    requested = {"repo_id": settings["repo_id"], "revision": settings.get("revision")}
    if path.exists() and provenance.exists():
        saved = json.loads(provenance.read_text())
        if any(saved.get(k) != v for k, v in requested.items()):
            raise ValueError("Tokenizer source changed; choose a new tokenizer path")
        if saved.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Target tokenizer file changed after it was downloaded")
        return path
    from huggingface_hub import hf_hub_download
    downloaded = Path(hf_hub_download(settings["repo_id"], "tokenizer.json",
                                      revision=settings.get("revision")))
    if path.exists() and path.read_bytes() != downloaded.read_bytes():
        raise ValueError("Existing tokenizer differs from the requested target; choose a new path")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        shutil.copyfile(downloaded, path)
    provenance.write_text(json.dumps({**requested, "resolved_revision": downloaded.parent.name,
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, indent=2) + "\n")
    print(f"Target tokenizer ready: {path}", flush=True)
    return path


def model_vocabulary_size(tokenizer, settings):
    minimum = max(tokenizer.get_vocab().values()) + 1
    size = settings.get("model_vocab_size", tokenizer.get_vocab_size())
    if type(size) is not int or size < minimum:
        raise ValueError("tokenizer.model_vocab_size must cover every tokenizer token ID")
    return size
