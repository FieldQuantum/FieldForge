"""Resolve trusted checkpoints from https://huggingface.co/FieldQuantum/FieldForge."""

from pathlib import Path

REPO_ID = "FieldQuantum/FieldForge"
PRETRAINED_MODELS = {
    "ff-dng-mp20": "FieldForge-MP20-PT.pt",
    "ff-dng-mp20-sft": "FieldForge-MP20-PT-SFT.pt",
    "ff-dng-mp20-sft-rl": "FieldForge-MP20-PT-SFT-RL.pt",
}


def resolve_pretrained(name: str) -> Path:
    """Download one of the released MP-20 checkpoints by alias or filename."""
    filename = PRETRAINED_MODELS.get(name, name)
    if filename not in PRETRAINED_MODELS.values():
        available = ", ".join(sorted(PRETRAINED_MODELS))
        raise ValueError(f"Unknown pretrained model {name!r}. Use a listed filename or {available}.")

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=REPO_ID, filename=filename))
