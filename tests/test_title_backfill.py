import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from google.api_core.exceptions import BadRequest

from test_title_inference import main


class TitleBackfillTests(unittest.TestCase):
    def setUp(self):
        self.lock = Mock()
        self.client = TestClient(main.app)

    def test_backfill_updates_only_missing_titles_and_releases_lock(self):
        reader = SimpleNamespace(
            metadata=SimpleNamespace(title=""),
            pages=[SimpleNamespace(extract_text=lambda: "Building and Zoning Code")],
        )
        with (
            patch.object(main, "DRY_RUN", False),
            patch.object(main, "acquire_lock", return_value=self.lock) as acquire,
            patch.object(main, "release_event_lock") as release,
            patch.object(main, "missing_title_document_names", return_value=["folder/code.pdf"]),
            patch.object(main, "download_pdf") as download,
            patch.object(main.pypdf, "PdfReader", return_value=reader),
            patch.object(main, "infer_title_from_text", return_value="Building and Zoning Code") as infer,
            patch.object(main, "update_missing_document_titles", return_value=2) as update,
        ):
            response = self.client.post("/backfill-titles")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "dry_run": False, "matched_documents": 1, "updated_documents": 1, "updated_rows": 2,
        })
        acquire.assert_called_once_with("jobs/title-backfill.lock", "title-backfill")
        self.assertEqual(download.call_args.args[:2], ("bkelly-mke-rag-pdf", "folder/code.pdf"))
        infer.assert_called_once_with("Building and Zoning Code")
        update.assert_called_once_with("folder/code.pdf", "Building and Zoning Code")
        release.assert_called_once_with(self.lock)

    def test_dry_run_queries_but_does_not_download_generate_or_update(self):
        with (
            patch.object(main, "DRY_RUN", True),
            patch.object(main, "acquire_lock", return_value=self.lock),
            patch.object(main, "release_event_lock") as release,
            patch.object(main, "missing_title_document_names", return_value=["code.pdf"]),
            patch.object(main, "download_pdf") as download,
            patch.object(main, "infer_title_from_text") as infer,
            patch.object(main, "update_missing_document_titles") as update,
        ):
            response = self.client.post("/backfill-titles")

        self.assertEqual(response.json(), {
            "dry_run": True, "matched_documents": 1, "updated_documents": 0, "updated_rows": 0,
        })
        download.assert_not_called()
        infer.assert_not_called()
        update.assert_not_called()
        release.assert_called_once_with(self.lock)

    def test_uses_filename_when_document_has_no_extractable_title(self):
        reader = SimpleNamespace(
            metadata=None,
            pages=[SimpleNamespace(extract_text=lambda: "")],
        )
        with (
            patch.object(main, "DRY_RUN", False),
            patch.object(main, "acquire_lock", return_value=self.lock),
            patch.object(main, "release_event_lock"),
            patch.object(main, "missing_title_document_names", return_value=["folder/code.pdf"]),
            patch.object(main, "download_pdf"),
            patch.object(main.pypdf, "PdfReader", return_value=reader),
            patch.object(main, "infer_title_from_text") as infer,
            patch.object(main, "update_missing_document_titles", return_value=1) as update,
        ):
            response = self.client.post("/backfill-titles")

        self.assertEqual(response.status_code, 200)
        infer.assert_not_called()
        update.assert_called_once_with("folder/code.pdf", "code.pdf")

    def test_no_matching_documents_releases_lock_without_writes(self):
        with (
            patch.object(main, "DRY_RUN", False),
            patch.object(main, "acquire_lock", return_value=self.lock),
            patch.object(main, "release_event_lock") as release,
            patch.object(main, "missing_title_document_names", return_value=[]),
            patch.object(main, "download_pdf") as download,
            patch.object(main, "update_missing_document_titles") as update,
        ):
            response = self.client.post("/backfill-titles")

        self.assertEqual(response.json()["matched_documents"], 0)
        download.assert_not_called()
        update.assert_not_called()
        release.assert_called_once_with(self.lock)

    def test_failure_releases_lock_and_reports_error(self):
        with (
            patch.object(main, "DRY_RUN", False),
            patch.object(main, "acquire_lock", return_value=self.lock),
            patch.object(main, "release_event_lock") as release,
            patch.object(main, "missing_title_document_names", return_value=["code.pdf"]),
            patch.object(main, "download_pdf", side_effect=HTTPException(404, "PDF not found")),
            patch.object(main, "update_missing_document_titles") as update,
        ):
            response = self.client.post("/backfill-titles")

        self.assertEqual(response.status_code, 404)
        update.assert_not_called()
        release.assert_called_once_with(self.lock)

    def test_lock_contention_does_not_query(self):
        with (
            patch.object(main, "acquire_lock", side_effect=HTTPException(503, "Lock held")),
            patch.object(main, "missing_title_document_names") as lookup,
            patch.object(main, "release_event_lock") as release,
        ):
            response = self.client.post("/backfill-titles")

        self.assertEqual(response.status_code, 503)
        lookup.assert_not_called()
        release.assert_not_called()

    def test_lookup_and_update_guard_against_overwriting_titles(self):
        query_job = Mock()
        query_job.result.return_value = [SimpleNamespace(name="code.pdf")]
        update_job = Mock()
        update_job.num_dml_affected_rows = 2
        with patch.object(main.bq_client, "query", side_effect=[query_job, update_job]) as query:
            self.assertEqual(main.missing_title_document_names(), ["code.pdf"])
            self.assertEqual(main.update_missing_document_titles("code.pdf", "Title"), 2)

        self.assertIn("SELECT DISTINCT name", query.call_args_list[0].args[0])
        self.assertIn("title IS NULL OR TRIM(title) = ''", query.call_args_list[0].args[0])
        self.assertIn("WHERE name = @name AND (title IS NULL OR TRIM(title) = '')", query.call_args_list[1].args[0])
        params = query.call_args_list[1].kwargs["job_config"].query_parameters
        self.assertEqual([(param.name, param.value) for param in params], [("name", "code.pdf"), ("title", "Title")])
        update_job.result.assert_called_once()

    def test_bigquery_failure_is_not_reported_as_success(self):
        with patch.object(main.bq_client, "query", side_effect=BadRequest("failed")):
            with self.assertRaises(HTTPException) as error:
                main.update_missing_document_titles("code.pdf", "Title")
        self.assertEqual(error.exception.status_code, 502)
