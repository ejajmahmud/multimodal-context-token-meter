"""Modality-specific token estimators and unified context budget diagnostics."""
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


_VALID_DETAILS = {"low", "medium", "high"}
_VALID_PDF_RES = {"low", "medium", "high"}


class ContextMeterError(ValueError):
    """Raised when modality inputs or meter configuration parameters are invalid."""


@dataclass(frozen=True)
class MeterConfig:
    """Calibration parameters for multimodal token metering."""

    base_image_tokens: int = 85
    tile_tokens: int = 170
    tile_size_px: int = 512
    audio_tokens_per_second: float = 25.0
    audio_overhead_tokens: int = 12
    pdf_text_tokens_per_page: int = 450
    message_framing_tokens: int = 4

    def __post_init__(self) -> None:
        if self.tile_size_px <= 0 or self.tile_tokens <= 0 or self.base_image_tokens < 0:
            raise ContextMeterError("Invalid image tile configuration")
        if self.audio_tokens_per_second <= 0:
            raise ContextMeterError("audio_tokens_per_second must be positive")


@dataclass(frozen=True)
class TextPart:
    label: str
    text: str


@dataclass(frozen=True)
class ImagePart:
    label: str
    width: int
    height: int
    detail: str = "high"

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ContextMeterError(f"Image '{self.label}' width and height must be positive")
        if self.detail not in _VALID_DETAILS:
            raise ContextMeterError(f"Image detail must be one of {sorted(_VALID_DETAILS)}")


@dataclass(frozen=True)
class AudioPart:
    label: str
    duration_ms: int

    def __post_init__(self) -> None:
        if self.duration_ms < 0:
            raise ContextMeterError(f"Audio '{self.label}' duration_ms cannot be negative")


@dataclass(frozen=True)
class PdfPart:
    label: str
    pages: int
    include_text: bool = True
    include_images: bool = True
    media_resolution: str = "medium"
    avg_chars_per_page: Optional[int] = None

    def __post_init__(self) -> None:
        if self.pages <= 0:
            raise ContextMeterError(f"PDF '{self.label}' pages must be positive")
        if not self.include_text and not self.include_images:
            raise ContextMeterError(f"PDF '{self.label}' must include at least one layer")
        if self.media_resolution not in _VALID_PDF_RES:
            raise ContextMeterError(f"PDF media_resolution must be one of {sorted(_VALID_PDF_RES)}")


@dataclass(frozen=True)
class PartEstimate:
    """Metered token breakdown for a single multimodal part."""

    label: str
    modality: str
    tokens: int
    details: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "modality": self.modality,
            "tokens": self.tokens,
            "details": self.details,
        }


@dataclass(frozen=True)
class MeterReport:
    """Unified multimodal context budget report and overflow diagnostics."""

    context_limit: int
    total_tokens: int
    remaining_tokens: int
    utilization: float
    overflow: bool
    overflow_tokens: int
    modality_tokens: Dict[str, int]
    estimates: Tuple[PartEstimate, ...]
    recommendations: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "context_limit": self.context_limit,
            "total_tokens": self.total_tokens,
            "remaining_tokens": self.remaining_tokens,
            "utilization": round(self.utilization, 4),
            "overflow": self.overflow,
            "overflow_tokens": self.overflow_tokens,
            "modality_tokens": self.modality_tokens,
            "estimates": [e.to_dict() for e in self.estimates],
            "recommendations": list(self.recommendations),
        }


def estimate_text_tokens(text: str, cfg: Optional[MeterConfig] = None) -> int:
    """Estimate tokens using UTF-8 byte length, CJK density, and symbol density."""
    conf = cfg or MeterConfig()
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    code_symbols = sum(1 for ch in text if ch in "{}[]();:=<>+-*/_")
    # Dense code punctuation & non-ASCII/CJK characters consume more tokens per char
    est = (ascii_chars / 4.0) + (non_ascii * 1.1) + (code_symbols * 0.22)
    return max(1, math.ceil(est)) + conf.message_framing_tokens


def estimate_image_tokens(
    width: int,
    height: int,
    detail: str = "high",
    cfg: Optional[MeterConfig] = None,
) -> Tuple[int, str]:
    """Estimate vision tokens using 2048px box fit + 768px short-side scale + 512px tiles."""
    conf = cfg or MeterConfig()
    if width <= 0 or height <= 0:
        raise ContextMeterError("Image width and height must be positive")
    if detail not in _VALID_DETAILS:
        raise ContextMeterError(f"Unsupported image detail '{detail}'")

    if detail == "low":
        return conf.base_image_tokens, f"{width}x{height} low-detail (1 base tile)"

    # Scale into 2048x2048 bounding box, then scale shortest side to 768px if larger
    scale = min(1.0, 2048.0 / max(width, height))
    w, h = width * scale, height * scale
    short_side = min(w, h)
    if short_side > 768.0:
        s2 = 768.0 / short_side
        w, h = w * s2, h * s2

    tiles_x = max(1, math.ceil(w / conf.tile_size_px))
    tiles_y = max(1, math.ceil(h / conf.tile_size_px))
    tiles = tiles_x * tiles_y
    if detail == "medium":
        tiles = max(1, math.ceil(tiles * 0.65))
    total = conf.base_image_tokens + (tiles * conf.tile_tokens)
    return total, f"{width}x{height} {detail} ({tiles_x}x{tiles_y}={tiles} tiles)"


def estimate_audio_tokens(duration_ms: int, cfg: Optional[MeterConfig] = None) -> Tuple[int, str]:
    """Estimate audio tokens from millisecond duration at configured frame rate."""
    conf = cfg or MeterConfig()
    if duration_ms < 0:
        raise ContextMeterError("duration_ms cannot be negative")
    if duration_ms == 0:
        return 0, "0 ms"
    secs = duration_ms / 1000.0
    tokens = conf.audio_overhead_tokens + math.ceil(secs * conf.audio_tokens_per_second)
    return tokens, f"{secs:.2f}s @ {conf.audio_tokens_per_second:.1f} tok/s"


def estimate_pdf_tokens(part: PdfPart, cfg: Optional[MeterConfig] = None) -> Tuple[int, str]:
    """Estimate PDF tokens across page_text and page_image layers."""
    conf = cfg or MeterConfig()
    text_tok = 0
    if part.include_text:
        per_page = (
            max(1, math.ceil(part.avg_chars_per_page / 4.0))
            if part.avg_chars_per_page is not None
            else conf.pdf_text_tokens_per_page
        )
        text_tok = part.pages * per_page

    img_tok = 0
    if part.include_images:
        per_page_img = {"low": 258, "medium": 595, "high": 1105}[part.media_resolution]
        img_tok = part.pages * per_page_img

    total = text_tok + img_tok
    return total, f"{part.pages} pages (text={text_tok}, image={img_tok}, res={part.media_resolution})"


def _coerce_part(item: Any) -> Any:
    if isinstance(item, (TextPart, ImagePart, AudioPart, PdfPart)):
        return item
    if isinstance(item, dict):
        mod = str(item.get("modality", "")).lower()
        label = str(item.get("label", mod or "part"))
        if mod == "text":
            return TextPart(label=label, text=str(item["text"]))
        if mod == "image":
            return ImagePart(label=label, width=int(item["width"]), height=int(item["height"]), detail=str(item.get("detail", "high")))
        if mod == "audio":
            return AudioPart(label=label, duration_ms=int(item["duration_ms"]))
        if mod == "pdf":
            return PdfPart(
                label=label,
                pages=int(item["pages"]),
                include_text=bool(item.get("include_text", True)),
                include_images=bool(item.get("include_images", True)),
                media_resolution=str(item.get("media_resolution", "medium")),
                avg_chars_per_page=item.get("avg_chars_per_page"),
            )
    raise ContextMeterError(f"Unsupported multimodal part: {item!r}")


def measure_multimodal_context(
    parts: Iterable[Any],
    context_limit: int = 128000,
    config: Optional[MeterConfig] = None,
) -> MeterReport:
    """Compute unified token usage and overflow diagnostics across multimodal inputs."""
    if context_limit <= 0:
        raise ContextMeterError("context_limit must be positive")
    cfg = config or MeterConfig()

    estimates: List[PartEstimate] = []
    modality_tokens: Dict[str, int] = {"text": 0, "image": 0, "audio": 0, "pdf": 0}

    for raw in parts:
        part = _coerce_part(raw)
        if isinstance(part, TextPart):
            tok = estimate_text_tokens(part.text, cfg)
            est = PartEstimate(part.label, "text", tok, f"{len(part.text)} chars")
        elif isinstance(part, ImagePart):
            tok, det = estimate_image_tokens(part.width, part.height, part.detail, cfg)
            est = PartEstimate(part.label, "image", tok, det)
        elif isinstance(part, AudioPart):
            tok, det = estimate_audio_tokens(part.duration_ms, cfg)
            est = PartEstimate(part.label, "audio", tok, det)
        else:
            tok, det = estimate_pdf_tokens(part, cfg)
            est = PartEstimate(part.label, "pdf", tok, det)

        modality_tokens[est.modality] += est.tokens
        estimates.append(est)

    total = sum(e.tokens for e in estimates)
    overflow = total > context_limit
    overflow_tokens = max(0, total - context_limit)
    remaining = max(0, context_limit - total)
    utilization = total / context_limit

    recommendations: List[str] = []
    if overflow:
        top = sorted(estimates, key=lambda e: e.tokens, reverse=True)[:2]
        top_desc = ", ".join(f"{t.label} ({t.tokens}t)" for t in top)
        recommendations.append(
            f"Overflow by {overflow_tokens} tokens; largest consumers: {top_desc}."
        )
        if modality_tokens["pdf"] > 0:
            recommendations.append("Switch PDF layers to page_text only or lower media_resolution.")
        if modality_tokens["image"] > 0:
            recommendations.append("Downgrade non-dense images from detail='high' to detail='low'.")
    else:
        recommendations.append(f"Within budget ({utilization:.1%} utilized, {remaining} tokens remaining).")

    return MeterReport(
        context_limit=context_limit,
        total_tokens=total,
        remaining_tokens=remaining,
        utilization=utilization,
        overflow=overflow,
        overflow_tokens=overflow_tokens,
        modality_tokens=modality_tokens,
        estimates=tuple(estimates),
        recommendations=tuple(recommendations),
    )
