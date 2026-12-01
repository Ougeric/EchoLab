import tempfile
import unittest
from pathlib import Path

from utils.experiment import prepare_output_directory


class OutputProtectionTests(unittest.TestCase):
    def test_existing_run_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run01"
            prepare_output_directory(out)
            marker = out / "metrics.json"
            marker.write_text('{"QWK": 0.8}')
            with self.assertRaises(FileExistsError):
                prepare_output_directory(out)
            self.assertEqual(marker.read_text(), '{"QWK": 0.8}')


if __name__ == "__main__":
    unittest.main()
