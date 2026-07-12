# Architecture notes

Written for a technical reader who wants to know what was actually built, what was deliberately
cheap, and why. This was a 48-hour hackathon build; the interesting part is the trade-offs.

## Request flow

`POST /api/generate` (one Vercel Python serverless function, `api/index.py`):

1. **Input.** JSON `note` or a PDF (`PyPDF2` text extraction). Rejected under 20 chars or over 50k.
2. **Retrieval.** The note is used as a query over a 3-document synthetic patient corpus
   (`SAMPLE_DOCS`), chunked by paragraph, scored by TF-IDF cosine similarity, top 3 chunks kept.
   Every response carries an `audit` block (documents scanned, chunks evaluated/used, method) and
   per-chunk `rag_sources` with scores and excerpts, so the frontend can attribute claims.
3. **Inference.** A fallback cascade, tried in order until one succeeds:
   Gemini (`gemini-2.0-flash`) → DeepSeek (`deepseek-chat`) → a deterministic `MOCK_RESPONSE`.
   Both providers get the same system prompt demanding strict JSON; `clean_json()` strips markdown
   fences before parsing. Failures are logged with the reason and the response says which `source`
   produced it.
4. **Output.** A flat JSON schema: `risk_score`, `risk_level`, `risk_factors`, typed `barriers`,
   prioritised `interventions` with rationales, `symptom_checks`, `escalation_triggers`,
   `risk_drivers`, plus the retrieval attribution.

There is a fourth fallback layer in the frontend: if the API is unreachable, `demo.html` serves its
own client-side mock and the mode chip flips to "Demo Mode". Four layers is a lot; the reason is a
hackathon demo in front of judges must not fail on stage, and each layer is labelled so nobody is
misled about what produced the output.

## Why TF-IDF and not embeddings

The retrieval prototype (Om's) used NumPy. Vercel's Python serverless bundle is capped at 50 MB;
NumPy plus an embedding model does not fit. The options were: move retrieval to an external service
(time, secrets, latency), drop retrieval, or reimplement TF-IDF in pure Python. We reimplemented:
~60 lines, no dependencies, identical algorithm, and retrieval quality is adequate for a 3-document
demo corpus.

Known limits, stated plainly: the implementation builds dense `N x V` term matrices in Python lists,
which is O(N·V) memory and would not scale past a toy corpus; TF-IDF has no semantic
generalisation, so paraphrases score poorly. A production version would use embeddings behind a
vector store, outside the serverless bundle. That is a roadmap item, not a patch.

## What is real and what is staged

- **Real:** the API pipeline end to end (input → retrieval → LLM → structured output), the PDF path,
  the fallback cascade, source attribution, the live deployment.
- **Staged:** the "Care Coordinator View" timeline/alerts panel in `demo.html` is static HTML with a
  fictional patient, labelled as an illustrative mock-up in the UI. It shows the intended product
  surface, not implemented functionality.
- **Synthetic:** all patient records are fabricated (`[SYNTHETIC RECORD]` markers, `SYNTH-` IDs).

## Testing

`tests/test_api.py` runs offline with no API keys: TF-IDF ranking and edge cases, JSON-fence
cleaning, endpoint contracts (health, full-schema mock response, 400/413 rejections, non-PDF upload
rejection). CI runs the suite on every push. There are no integration tests against live providers;
those would need secrets in CI and the hackathon scope did not justify it.

## Security posture

Keys come only from environment variables (never in code or git history). CORS is currently open
(`*`) because the demo is a public toy with no auth and no real data; any pilot deployment would
put authentication, rate limiting, and an allowlist in front of it before touching institutional
data.
