"""Resolve trusted checkpoints from https://huggingface.co/FieldQuantum/FieldForge."""

from pathlib import Path

REPO_ID = "FieldQuantum/FieldForge"
PRETRAINED_MODELS = {
    "ff-dng-mp20": "FieldForge-MP20-PT.pt",
    "ff-dng-mp20-sft": "FieldForge-MP20-PT-SFT.pt",
    "ff-dng-mp20-sft-rl": "FieldForge-MP20-PT-SFT-RL.pt",
    "ff-dng-alex-mp20": "FieldForge-AlexMP20-PT.pt",
    "ff-dng-alex-mp20-sft": "FieldForge-AlexMP20-PT-SFT.pt",
    "ff-dng-alex-mp20-sft-rl": "FieldForge-AlexMP20-PT-SFT-RL.pt",
}


def resolve_pretrained(name: str) -> Path:
    """Download a model alias or a repository-relative .pt file into the Hub cache."""
    filename = PRETRAINED_MODELS.get(name, name)
    if (
        not filename.endswith(".pt")
        or "\\" in filename
        or ":" in filename
        or any(part in {"", ".", ".."} for part in filename.split("/"))
    ):
        available = ", ".join(sorted(PRETRAINED_MODELS))
        raise ValueError(f"Unknown pretrained model {name!r}. Use a relative .pt path or {available}.")

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=REPO_ID, filename=filename))
