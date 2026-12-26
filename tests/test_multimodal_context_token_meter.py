"""Unit tests for multimodal-context-token-meter."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from multimodal_context_token_meter import (
    AudioPart,
    ContextMeterError,
    ImagePart,
    PdfPart,
    TextPart,
    estimate_audio_tokens,
    estimate_image_tokens,
    estimate_text_tokens,
    measure_multimodal_context,
)
from multimodal_context_token_meter.cli import main as cli_main


class TestMultimodalContextTokenMeter(unittest.TestCase):
    def test_vision_high_vs_low_detail_tiling(self) -> None:
        low_tok, _ = estimate_image_tokens(2048, 2048, detail="low")
        high_tok, _ = estimate_image_tokens(2048, 2048, detail="high")
        self.assertEqual(low_tok, 85)
        self.assertGreater(high_tok, low_tok)

    def test_audio_and_cjk_text_estimates(self) -> None:
        aud_tok, _ = estimate_audio_tokens(10000)
        self.assertEqual(aud_tok, 12 + 250)
        ascii_tok = estimate_text_tokens("hello world")
        cjk_tok = estimate_text_tokens("你好世界测试上下文长度")
        self.assertGreater(cjk_tok, ascii_tok)

    def test_pdf_layer_and_resolution_scaling(self) -> None:
        low_pdf = PdfPart("doc.pdf", pages=4, include_text=True, include_images=True, media_resolution="low")
        high_pdf = PdfPart("doc.pdf", pages=4, include_text=True, include_images=True, media_resolution="high")
        rep_low = measure_multimodal_context([low_pdf], context_limit=32000)
        rep_high = measure_multimodal_context([high_pdf], context_limit=32000)
        self.assertGreater(rep_high.total_tokens, rep_low.total_tokens)

    def test_detects_overflow_and_emits_trim_recommendations(self) -> None:
        parts = [
            TextPart("prompt", "Summarize"),
            ImagePart("huge.png", width=2000, height=2000, detail="high"),
            AudioPart("call.wav", duration_ms=60000),
            PdfPart("spec.pdf", pages=5, media_resolution="high"),
        ]
        rep = measure_multimodal_context(parts, context_limit=2000)
        self.assertTrue(rep.overflow)
        self.assertGreater(rep.overflow_tokens, 0)
        self.assertTrue(any("Overflow" in r for r in rep.recommendations))

    def test_rejects_invalid_modality_parameters(self) -> None:
        with self.assertRaises(ContextMeterError):
            ImagePart("bad", width=0, height=100)
        with self.assertRaises(ContextMeterError):
            AudioPart("bad", duration_ms=-1)
        with self.assertRaises(ContextMeterError):
            PdfPart("bad", pages=2, include_text=False, include_images=False)
        with self.assertRaises(ContextMeterError):
            measure_multimodal_context([], context_limit=0)

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertTrue(data["report"]["overflow"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ctx.json"
            p.write_text(
                json.dumps({
                    "context_limit": 8192,
                    "parts": [
                        {"modality": "text", "label": "q", "text": "hello"},
                        {"modality": "image", "label": "i", "width": 512, "height": 512, "detail": "low"},
                    ],
                }),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            out = json.loads(buf2.getvalue())
            self.assertFalse(out["overflow"])
            self.assertEqual(out["modality_tokens"]["image"], 85)
