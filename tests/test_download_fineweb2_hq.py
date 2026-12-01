import unittest

import pyarrow as pa

from pipelines.download_fineweb2_hq import align_shard_table


class DownloadFineWeb2HQTests(unittest.TestCase):
    def test_align_reorders_handles_duplicates_and_truncated_final_row(self):
        remote = pa.table(dict(
            text=["alpha", "beta", "dup", "dup", "gamma_full_document"],
            id=["id0", "id1", "id2", "id3", "id4"],
            url=["u0", "u1", "u2", "u3", "u4"],
            quality_score=[0.1, 0.2, 0.3, 0.4, 0.9],
        ))
        local = ["dup", "beta", "dup", "gamma_full"]
        aligned, stats = align_shard_table(remote, local, last_row_truncated=True)

        self.assertEqual(aligned["text"].to_pylist(), local)
        self.assertEqual(aligned["id"].to_pylist(), ["id2", "id1", "id3", "id4"])
        self.assertEqual(aligned["quality_score"].to_pylist(), [0.3, 0.2, 0.4, 0.9])
        self.assertEqual(stats["duplicate_text_matches"], 1)
        self.assertEqual(stats["truncated_original_chars"], len("gamma_full_document"))

        with self.assertRaisesRegex(ValueError, "Unmatched local text"):
            align_shard_table(remote, ["missing"], last_row_truncated=False)


if __name__ == "__main__":
    unittest.main()
