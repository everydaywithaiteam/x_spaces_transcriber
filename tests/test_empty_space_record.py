#!/usr/bin/env python3
"""Spaces that X lists on the profile but has no data for.

In Dec 2026 such links appeared next to the real Space, failed every run with
KeyError('metadata') and sent false "processing failing" emails. They are now
skipped, with one email if no Space from that day is processed within 24 hours.

Run:  python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_and_run  # noqa: E402
import pipeline  # noqa: E402
import test_space_failure_alert as base  # noqa: E402

SID, URL = base.SID, base.URL
REAL_URL = "https://x.com/i/spaces/1RealSpace0000"
ERR = "ERROR: {}: An extractor error has occurred. (caused by KeyError('metadata')); please report"


class DetectionTest(unittest.TestCase):
    def test_full_id_is_an_empty_record(self):
        self.assertTrue(pipeline.is_empty_space_record(Exception(ERR.format(SID)), SID))

    def test_truncated_id_stays_a_failure(self):
        self.assertFalse(pipeline.is_empty_space_record(Exception(ERR.format(SID[:13])), SID))

    def test_other_errors_stay_failures(self):
        self.assertFalse(pipeline.is_empty_space_record(Exception(f"ERROR: {SID}: HTTP 403"), SID))

    def test_fetch_space_meta_flags_it(self):
        fake = mock.MagicMock()
        ydl = fake.YoutubeDL.return_value.__enter__.return_value
        ydl.extract_info.side_effect = Exception(ERR.format(SID))
        with mock.patch.dict(sys.modules, {"yt_dlp": fake}):
            self.assertTrue(pipeline.fetch_space_meta(URL)["no_data"])


class EmptySpaceRunTest(base.RunHarness):
    def setUp(self):
        super().setUp()
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.empty_ids = {SID}

        def meta(url, *a, **k):
            empty = pipeline.extract_space_id(url) in self.empty_ids
            return {"recorded_date": None if empty else self.today,
                    "live_status": None if empty else "was_live", "no_data": empty}

        p = mock.patch.object(check_and_run, "fetch_space_meta", meta)
        p.start()
        self.addCleanup(p.stop)
        self.download_error = None

    def age(self, hours=25):
        """Move everything recorded so far into the past."""
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        self.state["empty_spaces"][SID]["since"] = since.isoformat()
        for entry in self.state["processed"].values():
            entry["recorded_date"] = since.astimezone().strftime("%Y-%m-%d")

    def test_never_counts_as_a_failure(self):
        for _ in range(base.THRESHOLD + 2):
            self.assertEqual(self.run_once(), [])
        self.assertNotIn("space_failures", self.state)
        self.assertNotIn(SID, self.state["processed"])

    def test_no_email_when_that_days_space_was_processed(self):
        self.urls = [URL, REAL_URL]
        self.run_once()
        self.age()
        self.assertEqual(self.run_once(), [])
        # Still listed: must stay settled, not start a new 24-hour clock.
        self.assertTrue(self.state["empty_spaces"][SID]["settled"])
        self.urls = [REAL_URL]
        self.run_once()
        self.assertNotIn("empty_spaces", self.state)

    def test_one_email_when_nothing_was_processed_even_off_profile(self):
        self.run_once()
        self.urls = []
        self.age(23)
        self.assertEqual(self.run_once(), [])
        self.age(25)
        subjects = self.run_once()
        self.assertEqual(len(subjects), 1)
        self.assertIn("possible missed", subjects[0])
        self.assertIn(URL, self.send.call_args.args[1])
        self.assertEqual(self.run_once(), [])

    def test_failed_send_is_retried(self):
        self.run_once()
        self.age()
        self.send.return_value = False
        self.run_once()
        self.send.return_value = True
        self.assertEqual(len(self.run_once()), 1)

    def test_processed_normally_once_data_appears(self):
        self.run_once()
        self.empty_ids = set()
        self.run_once()
        self.assertIn(SID, self.state["processed"])
        self.assertNotIn("empty_spaces", self.state)

    def test_dry_run_records_nothing(self):
        self.args.dry_run = True
        self.run_once()
        self.assertNotIn("empty_spaces", self.state)


if __name__ == "__main__":
    unittest.main()
