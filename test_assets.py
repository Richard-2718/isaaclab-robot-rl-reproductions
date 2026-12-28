"""Offline checks for the Isaac 6.2 asset cache."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import fetch_assets as assets


class AssetTests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(len(assets.SHA256), 28)
        for name, digest in assets.SHA256.items():
            self.assertRegex(name, r"^Isaac/[A-Za-z0-9_./]+$")
            self.assertNotIn("..", name.split("/"))
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dest = Path(directory.name)
        self.relative = "Isaac/example.usda"
        self.file = self.dest / self.relative
        self.data = b"#usda 1.0\n"
        self.request = self.enterContext(patch.object(assets, "build_opener")).return_value.open

    def fetch_one(self):
        manifest = {self.relative: hashlib.sha256(self.data).hexdigest()}
        with patch.object(assets, "SHA256", manifest):
            return assets.fetch(self.dest)

    def test_download_and_reuse(self):
        self.request.return_value = io.BytesIO(self.data)
        self.assertEqual(self.fetch_one(), 1)
        self.assertEqual(self.file.read_bytes(), self.data)
        self.assertEqual(self.fetch_one(), 0)
        self.request.assert_called_once_with(assets.ROOT + self.relative, timeout=60)

    def test_bad_cache_is_preserved(self):
        self.file.parent.mkdir()
        self.file.write_bytes(b"local edits")
        with self.assertRaisesRegex(ValueError, "Cached SHA-256 mismatch"):
            self.fetch_one()
        self.request.assert_not_called()
        self.assertEqual(self.file.read_bytes(), b"local edits")

    def test_invalid_response_is_discarded(self):
        self.request.return_value = io.BytesIO(b"truncated")
        with self.assertRaisesRegex(ValueError, "Downloaded SHA-256 mismatch"):
            self.fetch_one()
        self.assertFalse(self.file.exists())

    def test_network_error_names_the_file(self):
        self.request.side_effect = URLError("offline")
        with self.assertRaisesRegex(OSError, "Download failed.*example.usda.*offline"):
            self.fetch_one()
        self.assertFalse(self.file.exists())


if __name__ == "__main__":
    unittest.main()
