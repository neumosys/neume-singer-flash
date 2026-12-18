"""Offline checks that require no weights, references or GPU."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import setup_models
from singer.direct.render import harmonic_guide
from singer.engine import Singer, paired_controls


class DirectTest(unittest.TestCase):
    def test_controls_preserve_pitch_and_timing_on_odd_frames(self):
        x = torch.arange(3).float()[:, None]
        result = paired_controls(x.expand(-1, 768), (x + 1).expand(-1, 512),
                                 (x + 2).expand(-1, 7), x[:, 0] / 4)
        self.assertEqual(result.shape, (2, 1296))
        self.assertEqual(result.dtype, torch.float16)
        self.assertEqual(result[:, 0].tolist(), [0.5, 1])
        self.assertEqual(result[:, 768].tolist(), [1.5, 1.5])
        self.assertEqual(result[:, 1280].tolist(), [2, 4])
        self.assertEqual(result[:, 1288].tolist(), [3, 0])
        self.assertEqual(result[:, 1295].tolist(), [0.25, 0])

    def test_guide(self):
        controls = torch.zeros(5, 1296)
        self.assertFalse(harmonic_guide(controls).any())
        controls[2, 1281] = 1
        guide = harmonic_guide(controls)
        self.assertEqual(len(guide), 5 * 1920)
        self.assertTrue(guide.isfinite().all())
        self.assertGreater(guide.abs().max().item(), 0.1)
        self.assertFalse(guide[:1920].any() or guide[-1920:].any())

    def test_local_phonemes(self):
        # The phonemizer can be exercised without loading the networks.
        singer = Singer.__new__(Singer)
        singer._backs = {}
        examples = [("ne", "चिसो", "c ɪ s oː"), ("hi", "आसमान", "aː s m aː n"),
                    ("en", "hello", "h ə l oʊ")]
        for language, word, expected in examples:
            with self.subTest(language=language):
                singer.voc = {phone: i for i, phone in enumerate(expected.split())}
                ids, phones = singer._phonemes([word], language)
                self.assertEqual(phones, [expected])
                self.assertEqual(len(ids[0]), len(expected.split()))

    def test_installer_verifies_contents_offline(self):
        manifest = {"test": {"revision": "test", "files": {
            "file": [3, hashlib.sha256(b"yes").hexdigest()]}}}
        with TemporaryDirectory() as tmp, patch.object(setup_models, "MANIFEST", manifest):
            path = Path(tmp) / "file"
            self.assertEqual(setup_models.missing(tmp), ["file"])
            path.write_bytes(b"bad")
            self.assertEqual(setup_models.missing(tmp, verify=True), ["file"])
            path.write_bytes(b"yes")
            self.assertEqual(setup_models.ensure(tmp, verify=True), [])
            self.assertTrue((Path(tmp) / "voices").is_dir())
