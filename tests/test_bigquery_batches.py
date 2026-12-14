import json
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from google.auth.credentials import AnonymousCredentials
from google.cloud import bigquery

from test_title_inference import main


class BigQueryBatchTests(unittest.TestCase):
    def setUp(self):
        self.client = bigquery.Client(project="test-project", credentials=AnonymousCredentials())
        self.client_patch = patch.object(main, "bq_client", self.client)
        self.project_patch = patch.object(main, "PROJECT_ID", "test-project")
        self.client_patch.start()
        self.project_patch.start()
        self.addCleanup(self.client_patch.stop)
        self.addCleanup(self.project_patch.stop)

    def test_large_unicode_document_is_split_below_request_limit(self):
        chunks = [{"page": index + 1, "text": "\U0001f600" * 100_000} for index in range(12)]
        embeddings = [[float(index)] for index in range(len(chunks))]
        requests = []

        def capture_request(*args, **kwargs):
            requests.append(kwargs["data"])
            return {}

        with patch.object(self.client, "_call_api", side_effect=capture_request):
            main.insert_into_bigquery(chunks, embeddings, "doc.pdf", "pdf")

        self.assertGreater(len(requests), 1)
        for request in requests:
            self.assertLessEqual(len(json.dumps(request).encode("utf-8")), 8 * 1024 * 1024)
        rows = [item["json"] for request in requests for item in request["rows"]]
        self.assertEqual(len(rows), len(chunks))
        self.assertEqual([row["chunk_id"] for row in rows], [f"doc.pdf_{i}" for i in range(len(chunks))])
        self.assertEqual([row["embedding"] for row in rows], embeddings)

    def test_oversized_row_is_rejected_before_any_write(self):
        chunks = [
            {"page": 1, "text": "valid"},
            {"page": 2, "text": "x" * (9 * 1024 * 1024)},
        ]
        with patch.object(self.client, "_call_api") as call_api:
            with self.assertRaises(HTTPException):
                main.insert_into_bigquery(chunks, [[1.0], [2.0]], "doc.pdf", "pdf")
            call_api.assert_not_called()

    def test_request_size_boundary_accounts_for_envelope_and_separators(self):
        row = {
            "chunk_id": "doc.pdf_0",
            "doc_id": "doc.pdf",
            "source_type": "pdf",
            "content": "text",
            "metadata": json.dumps({"page": 1}),
            "embedding": [1.0],
        }
        wrapped_row = {"json": row, "insertId": "0" * 36}
        limit = len(json.dumps({"rows": [wrapped_row, wrapped_row]}).encode("utf-8"))
        requests = []
        with (
            patch.object(main, "BIGQUERY_MAX_REQUEST_BYTES", limit),
            patch.object(self.client, "_call_api", side_effect=lambda *a, **k: requests.append(k["data"]) or {}),
        ):
            main.insert_into_bigquery([{"page": 1, "text": "text"}] * 3, [[1.0]] * 3, "doc.pdf", "pdf")

        self.assertEqual([len(request["rows"]) for request in requests], [2, 1])
        self.assertEqual(len(json.dumps(requests[0]).encode("utf-8")), limit)

    def test_batch_row_limit_splits_small_rows(self):
        requests = []
        with patch.object(self.client, "_call_api", side_effect=lambda *a, **k: requests.append(k["data"]) or {}):
            main.insert_into_bigquery([{"page": 1, "text": "x"}] * 501, [[1.0]] * 501, "doc.pdf", "pdf")
        self.assertEqual([len(request["rows"]) for request in requests], [500, 1])

    def test_mismatched_embedding_count_is_rejected_before_any_write(self):
        with patch.object(self.client, "_call_api") as call_api:
            with self.assertRaises(HTTPException):
                main.insert_into_bigquery([{"page": 1, "text": "x"}], [], "doc.pdf", "pdf")
            call_api.assert_not_called()

    def test_later_batch_failure_stops_insertion(self):
        chunks = [{"page": index, "text": "x" * 1_000_000} for index in range(20)]
        with patch.object(
            self.client,
            "_call_api",
            side_effect=[{}, {"insertErrors": [{"index": 0, "errors": [{"message": "failed"}]}]}],
        ) as call_api:
            with self.assertRaises(HTTPException):
                main.insert_into_bigquery(chunks, [[1.0]] * len(chunks), "doc.pdf", "pdf")
            self.assertEqual(call_api.call_count, 2)
