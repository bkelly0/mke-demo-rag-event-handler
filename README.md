# PDF event handler

## Backfill missing titles

Send `POST /backfill-titles` with no request body to the Cloud Run service from
the workflow. The endpoint looks for documents whose title is null, empty, or
whitespace. It reads the corresponding PDFs from `bkelly-mke-rag-pdf`, uses the
same metadata, content, and filename title fallback as ingestion, and updates
only rows whose titles are still missing. It does not create embeddings.

The JSON response includes `dry_run`, `matched_documents` (distinct object names),
`updated_documents`, and `updated_rows`. With `DRY_RUN=true`, the endpoint only
counts matching names; it does not download PDFs, call the model, or update rows.

The job uses `jobs/title-backfill.lock` in `bkelly-mke-rag-pdf-locks`. A
concurrent run receives HTTP 503. If an instance stops unexpectedly and leaves
the lock behind, confirm the original run has stopped before removing the lock
and retrying. Completed updates are retained, and retries only select rows that
still need titles. A failed document stops the run and returns an error.

The service account needs read access to the PDF bucket, create and delete access
to the lock bucket, BigQuery query and update permissions, and Vertex AI access.
The workflow must be able to reach the service's configured internal ingress.
BigQuery can temporarily reject updates to recently streamed rows; retry after
the streaming-buffer restriction has cleared.

The documents table stores object names, not bucket names or object generations.
The backfill therefore reads the current object of that name in the specified
source bucket.
