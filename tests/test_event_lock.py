import asyncio
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from google.api_core.exceptions import PreconditionFailed

from test_title_inference import main


class EventLockTests(unittest.TestCase):
    def setUp(self):
        self.event = main.StorageObjectData(
            bucket="source",
            name="file.pdf",
            generation="1",
            metageneration="1",
            size="100",
        )
        self.lock = Mock(name="lock")
        self.lock.generation = 123
        self.lock.name = "events/lock"

    def run_event(self):
        return asyncio.run(main.root(
            self.event,
            ce_type="google.cloud.storage.object.v1.finalized",
            ce_id="event-1",
        ))

    def test_create_only_lock_and_generation_matched_release(self):
        with patch.object(main.storage_client, "bucket") as bucket:
            bucket.return_value.blob.return_value = self.lock
            lock = main.acquire_event_lock("event-1")
            main.release_event_lock(lock)

        bucket.assert_called_once_with("bkelly-mke-rag-pdf-locks")
        self.lock.upload_from_string.assert_called_once_with("event-1", if_generation_match=0)
        self.lock.delete.assert_called_once_with(if_generation_match=123)

    def test_existing_lock_requests_retry(self):
        self.lock.upload_from_string.side_effect = PreconditionFailed("exists")
        with patch.object(main.storage_client, "bucket") as bucket:
            bucket.return_value.blob.return_value = self.lock
            with self.assertRaises(HTTPException) as error:
                main.acquire_event_lock("event-1")
        self.assertEqual(error.exception.status_code, 503)
        self.lock.delete.assert_not_called()

    def test_completed_event_is_checked_under_lock(self):
        calls = Mock()
        calls.acquire.return_value = self.lock
        calls.exists.return_value = True
        with (
            patch.object(main, "acquire_event_lock", calls.acquire),
            patch.object(main, "document_event_exists", calls.exists),
            patch.object(main, "release_event_lock", calls.release),
            patch.object(main, "download_file") as download,
        ):
            result = self.run_event()

        self.assertEqual(result["message"], "File Already Processed")
        self.assertEqual(
            calls.mock_calls,
            [unittest.mock.call.acquire("event-1"),
             unittest.mock.call.exists("event-1"),
             unittest.mock.call.release(self.lock)],
        )
        download.assert_not_called()

    def test_completion_written_after_chunks_then_lock_released(self):
        calls = Mock()
        calls.acquire.return_value = self.lock
        with (
            patch.object(main, "DRY_RUN", False),
            patch.object(main, "acquire_event_lock", calls.acquire),
            patch.object(main, "release_event_lock", calls.release),
            patch.object(main, "document_event_exists", return_value=False),
            patch.object(main, "document_chunks_exist", return_value=False),
            patch.object(main, "download_file", return_value="not-a-real-file"),
            patch.object(main, "process_pdf_file", return_value=([{"page": 1, "text": "x"}], [[1.0]], 0.1, "Title")),
            patch.object(main, "insert_into_bigquery", calls.insert),
            patch.object(main, "write_document_log_to_bigquery", calls.complete),
        ):
            self.assertEqual(self.run_event()["message"], "File Processed")

        self.assertEqual(
            calls.mock_calls,
            [unittest.mock.call.acquire("event-1"),
             unittest.mock.call.insert([{"page": 1, "text": "x"}], [[1.0]], "file.pdf", "pdf"),
             unittest.mock.call.complete("file.pdf", 0.1, "event-1", "Title"),
             unittest.mock.call.release(self.lock)],
        )

    def test_write_failures_retain_lock_for_manual_recovery(self):
        for failing_write in ("chunks", "completion"):
            with self.subTest(failing_write=failing_write):
                with (
                    patch.object(main, "DRY_RUN", False),
                    patch.object(main, "acquire_event_lock", return_value=self.lock),
                    patch.object(main, "release_event_lock") as release,
                    patch.object(main, "document_event_exists", return_value=False),
                    patch.object(main, "document_chunks_exist", return_value=False),
                    patch.object(main, "download_file", return_value="not-a-real-file"),
                    patch.object(main, "process_pdf_file", return_value=([{"page": 1, "text": "x"}], [[1.0]], 0.1, "Title")),
                    patch.object(main, "insert_into_bigquery", side_effect=RuntimeError("write failed") if failing_write == "chunks" else None),
                    patch.object(main, "write_document_log_to_bigquery", side_effect=RuntimeError("write failed") if failing_write == "completion" else None),
                ):
                    with self.assertRaises(RuntimeError):
                        self.run_event()
                    release.assert_not_called()

    def test_failure_before_writes_releases_lock(self):
        with (
            patch.object(main, "acquire_event_lock", return_value=self.lock),
            patch.object(main, "release_event_lock") as release,
            patch.object(main, "document_event_exists", return_value=False),
            patch.object(main, "document_chunks_exist", return_value=False),
            patch.object(main, "download_file", side_effect=RuntimeError("download failed")),
        ):
            with self.assertRaises(RuntimeError):
                self.run_event()
            release.assert_called_once_with(self.lock)

    def test_dry_run_writes_completion_without_chunks(self):
        with (
            patch.object(main, "DRY_RUN", True),
            patch.object(main, "acquire_event_lock", return_value=self.lock),
            patch.object(main, "release_event_lock") as release,
            patch.object(main, "document_event_exists", return_value=False),
            patch.object(main, "document_chunks_exist", return_value=False),
            patch.object(main, "download_file", return_value="not-a-real-file"),
            patch.object(main, "process_pdf_file", return_value=([{"page": 1, "text": "x"}], [], 0.1, "Title")),
            patch.object(main, "insert_into_bigquery") as insert,
            patch.object(main, "write_document_log_to_bigquery") as complete,
        ):
            self.run_event()
            insert.assert_not_called()
            complete.assert_called_once_with("file.pdf", 0.1, "event-1", "Title")
            release.assert_called_once_with(self.lock)
