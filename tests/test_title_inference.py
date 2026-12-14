import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

os.environ["BIGQUERY_DATASET"] = "test_dataset"
os.environ["BIGQUERY_TABLE"] = "test_table"

import google.cloud.bigquery as bigquery
import google.cloud.storage as storage
import vertexai
import vertexai.language_models as language_models
from google import genai

with (
    patch.object(storage, "Client"),
    patch.object(bigquery, "Client"),
    patch.object(vertexai, "init"),
    patch.object(language_models.TextEmbeddingModel, "from_pretrained"),
    patch.object(genai, "Client"),
):
    import main


class TitleInferenceTests(unittest.TestCase):
    def process_pdf(self, metadata_title: str | None, model_title: str, dry_run: bool = False):
        page = SimpleNamespace(
            extract_text=lambda: "MILWAUKEE CODE OF ORDINANCES\nVOLUME 2\nBuilding and Zoning Code"
        )
        reader = SimpleNamespace(
            metadata=SimpleNamespace(title=metadata_title),
            pages=[page],
        )
        with (
            patch.object(main, "DRY_RUN", dry_run),
            patch.object(main.pypdf, "PdfReader", return_value=reader),
            patch.object(main, "embed_text_chunks", return_value=([], [])),
            patch.object(main, "log_costs", return_value=0.0),
            patch.object(
                main.title_client.models,
                "generate_content",
                return_value=SimpleNamespace(text=json.dumps({"title": model_title})),
            ) as generate_content,
        ):
            _, _, _, title = main.process_pdf_file("unused.pdf", "incoming/Master-V2.pdf")

        return title, generate_content

    def test_uses_content_title_when_metadata_is_missing(self):
        title, generate_content = self.process_pdf(
            None,
            "Milwaukee Code of Ordinances - Volume 2: Building and Zoning Code",
        )

        self.assertEqual(
            title,
            "Milwaukee Code of Ordinances - Volume 2: Building and Zoning Code",
        )
        generate_content.assert_called_once()

    def test_uses_basename_when_model_cannot_determine_title(self):
        title, _ = self.process_pdf(None, "")

        self.assertEqual(title, "Master-V2.pdf")

    def test_metadata_title_takes_precedence(self):
        title, generate_content = self.process_pdf(" Metadata Title ", "Generated Title")

        self.assertEqual(title, "Metadata Title")
        generate_content.assert_not_called()

    def test_dry_run_uses_basename_without_calling_model(self):
        title, generate_content = self.process_pdf(None, "Generated Title", dry_run=True)

        self.assertEqual(title, "Master-V2.pdf")
        generate_content.assert_not_called()

    def test_empty_model_response_is_reported_as_error(self):
        with (
            patch.object(main, "DRY_RUN", False),
            patch.object(
                main.title_client.models,
                "generate_content",
                return_value=SimpleNamespace(text=None),
            ),
        ):
            with self.assertRaises(HTTPException) as error:
                main.infer_title_from_text("Document text")

        self.assertEqual(error.exception.status_code, 502)
