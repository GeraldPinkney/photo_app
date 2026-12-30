"""Curated CLIP prompt packs and repeatable offline prompt-embedding bank builder.

Keeps heavy text-encoder dependencies (``transformers``, ``torch``) lazily loaded so runtime
ONNX vision inference and unit tests never require text-encoder packages.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from photo_app.classifiers.onnx_clip import average_normalized_vectors, l2_normalize

WALL_WORTHY_LABEL = "wall_worthy"
DEFAULT_HF_CLIP_TEXT_MODEL = "openai/clip-vit-base-patch32"


@runtime_checkable
class TextEncoder(Protocol):
    """Protocol for offline CLIP text encoders producing aligned prompt vectors."""

    def encode_texts(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Encode ``texts`` into equal-length embedding vectors."""
        ...


@dataclass(frozen=True, slots=True)
class PromptPack:
    """Curated prompt templates for positive categories, utilitarian exclusions, and interest."""

    model_name: str
    prompt_version: str
    categories: Mapping[str, tuple[str, ...]]
    exclusions: Mapping[str, tuple[str, ...]]
    negative_anchors: tuple[str, ...]
    exclusion_negative_anchors: Mapping[str, tuple[str, ...]]
    wall_worthy_positive: tuple[str, ...]
    wall_worthy_negative: tuple[str, ...]


DEFAULT_PROMPT_PACK = PromptPack(
    model_name="clip-vit-b32-int8",
    prompt_version="wall-worthy-v1",
    categories={
        "family_people": (
            "a warm candid photograph of family members smiling together",
            "a personal portrait photograph of people enjoying time together",
            "a memorable photograph of loved ones outdoors or at home",
        ),
        "pets": (
            "a sharp candid photograph of a pet dog or cat",
            "an expressive close-up photograph of a beloved family pet",
        ),
        "landscape_nature": (
            "a scenic landscape photograph of mountains, coast, forest, or sunset",
            "a beautiful outdoor nature photograph with rich natural lighting",
            "a dramatic scenic vista or botanical garden photograph",
        ),
        "travel_architecture": (
            "a memorable travel photograph of historic architecture or city streets",
            "a vacation photograph of a landmark, harbor, bridge, or scenic town",
        ),
        "celebration": (
            "a joyful photograph of a birthday, wedding, holiday, or family celebration",
            "a festive gathering photograph with smiling people celebrating",
        ),
    },
    exclusions={
        "receipt": (
            "a photograph of a paper shopping receipt or printed cash register slip",
            "a close-up snapshot of an itemized paper invoice or payment bill",
        ),
        "document": (
            "a photograph of a printed text document, letter, form, or contract page",
            "a close-up snapshot of typed black text on white paper",
        ),
        "screenshot": (
            "a smartphone or computer screenshot showing app menus, chat messages, or UI",
            "a digital screen capture of a web page, spreadsheet, or mobile interface",
        ),
        "whiteboard": (
            "a photograph of a conference room whiteboard covered in marker notes and diagrams",
            "a classroom or office presentation slide projected on a screen",
        ),
        "product_label": (
            "a close-up photo of a battery specification plate, barcode, or serial number label",
            "a utilitarian photo of an appliance rating sticker, model number, or utility meter",
            "a close-up photo of a price tag, nutritional label, or packaging text",
        ),
        "reference_snapshot": (
            "a quick utilitarian reference snapshot taken only to remember information or parts",
            "a utilitarian photo of a parking bay sign, router sticker, or wiring diagram",
        ),
    },
    negative_anchors=(
        "a natural candid personal photograph of people, pets, travel, or scenery",
        "a colorful outdoor vacation photograph with natural depth and lighting",
        "a memorable family photograph suitable for framing on a wall",
    ),
    exclusion_negative_anchors={
        "whiteboard": ("an outdoor scenic photograph or family portrait without text boards",),
        "product_label": (
            "a scenic landscape, portrait, or travel photograph with no labels or barcodes",
        ),
    },
    wall_worthy_positive=(
        "a frame-worthy memorable photograph with strong composition and emotional appeal",
        "a stunning travel, landscape, family, pet, or celebration photograph worth displaying",
        "a joyful candid personal memory with vibrant lighting and clear subject",
    ),
    wall_worthy_negative=(
        "a mundane casual indoor snapshot of an ordinary everyday object sent in a chat",
        "a plain unremarkable quick snapshot of a houseplant on a windowsill or desk clutter",
        "a boring errand snapshot of an item on a shop shelf, counter, or floor",
    ),
)


def _encode_unit_vectors(
    encoder: TextEncoder,
    texts: Sequence[str],
) -> tuple[tuple[float, ...], ...]:
    if not texts:
        return ()
    raw = encoder.encode_texts(texts)
    if len(raw) != len(texts):
        raise ValueError(f"TextEncoder returned {len(raw)} vectors for {len(texts)} prompts")
    return tuple(l2_normalize(vec) for vec in raw)


def build_prompt_embedding_bank(
    pack: PromptPack,
    encoder: TextEncoder,
    *,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Encode ``pack`` into a JSON prompt bank compatible with ``PromptEmbeddingStore``."""
    prompts: dict[str, list[float]] = {}
    for label, texts in pack.categories.items():
        prompts[label] = list(average_normalized_vectors(_encode_unit_vectors(encoder, texts)))
    for label, texts in pack.exclusions.items():
        prompts[label] = list(average_normalized_vectors(_encode_unit_vectors(encoder, texts)))

    if pack.wall_worthy_positive:
        prompts[WALL_WORTHY_LABEL] = list(
            average_normalized_vectors(_encode_unit_vectors(encoder, pack.wall_worthy_positive))
        )

    negative_anchors = [list(v) for v in _encode_unit_vectors(encoder, pack.negative_anchors)]
    exclusion_negative_anchors: dict[str, list[list[float]]] = {
        label: [list(v) for v in _encode_unit_vectors(encoder, texts)]
        for label, texts in pack.exclusion_negative_anchors.items()
        if texts
    }
    if pack.wall_worthy_negative:
        exclusion_negative_anchors[WALL_WORTHY_LABEL] = [
            list(v) for v in _encode_unit_vectors(encoder, pack.wall_worthy_negative)
        ]

    resolved_version = model_version or f"{pack.model_name}:{pack.prompt_version}"
    return {
        "model_version": resolved_version,
        "prompts": prompts,
        "negative_anchors": negative_anchors,
        "exclusion_negative_anchors": exclusion_negative_anchors,
    }


def write_prompt_embedding_bank(
    pack: PromptPack,
    encoder: TextEncoder,
    output_path: Path,
    *,
    model_version: str | None = None,
) -> Path:
    """Build and write a deterministic prompt-embedding JSON bank to ``output_path``."""
    payload = build_prompt_embedding_bank(pack, encoder, model_version=model_version)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path


class TransformersClipTextEncoder:
    """Lazy offline CLIP text encoder backed by optional ``transformers`` + ``torch``."""

    def __init__(self, hf_model_id: str = DEFAULT_HF_CLIP_TEXT_MODEL) -> None:
        self._hf_model_id = hf_model_id

    def encode_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Encode ``texts`` with Hugging Face CLIP text tower (loaded lazily on demand)."""
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise RuntimeError(
                "Generating prompt embeddings offline requires optional 'transformers' and 'torch' "
                "packages. Run with: uv run --with transformers --with torch photo-app models "
                "build-embeddings --output <path>"
            ) from exc

        processor = transformers.CLIPProcessor.from_pretrained(self._hf_model_id)
        model = transformers.CLIPModel.from_pretrained(self._hf_model_id)
        model.eval()
        inputs = processor(text=list(texts), return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            features = model.get_text_features(**inputs)
        if not isinstance(features, torch.Tensor):
            text_embeds = getattr(features, "text_embeds", None)
            features = text_embeds if text_embeds is not None else features.pooler_output
        return [tuple(float(v) for v in row) for row in features.cpu().tolist()]
