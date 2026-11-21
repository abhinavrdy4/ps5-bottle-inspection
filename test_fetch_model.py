"""Check interrupted byte ranges and hosts that ignore range requests."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import fetch_model


class ModelDownloadTests(unittest.TestCase):
    def response(self, payload, status, content_range=None):
        reply = BytesIO(payload)
        reply.status = status
        reply.headers = {"Content-Range": content_range}
        return reply

    def test_retries_from_last_received_byte(self):
        payload = b"verified model bytes"
        size = len(payload)
        first = self.response(payload[:7], 206, f"bytes 0-{size-1}/{size}")
        second = self.response(payload[7:], 206, f"bytes 7-{size-1}/{size}")
        with TemporaryDirectory() as directory, patch.object(fetch_model, "DIR", Path(directory)), \
                patch.object(fetch_model, "urlopen", side_effect=[first, second]) as request, \
                patch.object(fetch_model, "sleep"):
            fetch_model.fetch("model", "url", size, sha256(payload).hexdigest())
            self.assertEqual((Path(directory)/"model").read_bytes(), payload)
            self.assertEqual(request.call_args_list[1].args[0].get_header("Range"), f"bytes=7-{size-1}")
            self.assertFalse((Path(directory)/"model.part").exists())

    def test_full_response_replaces_partial_file(self):
        with TemporaryDirectory() as directory:
            partial = Path(directory)/"weights.part"
            partial.write_bytes(b"first")
            with patch.object(fetch_model, "urlopen", return_value=self.response(b"first and last", 200)):
                fetch_model.transfer("https://example.com/model", partial, 14)
            self.assertEqual(partial.read_bytes(), b"first and last")


if __name__ == "__main__":
    unittest.main()
