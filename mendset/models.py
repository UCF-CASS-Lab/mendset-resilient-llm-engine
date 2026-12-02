"""Admit only the approved local GPT-OSS-120B configuration before loading."""
import hashlib
from pathlib import Path

CONFIG_SHA256 = "933aeb666a3fd851133ddd7686414f369bc564c4185fb5704416550879f10566"


def approved_model(model):
    path = Path(model).resolve()
    config = path / "config.json"
    if not path.is_dir() or not config.is_file() or hashlib.sha256(config.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("This engine requires the approved local GPT-OSS-120B model directory.")
    return str(path)
