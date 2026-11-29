# Chronic child malnutrition in Ecuador: risk scorecard and LLM assistant

An interpretable risk scorecard that tells social workers which families to visit
first, and an LLM assistant that explains each score, recommends the services of
Ecuador's national plan with citations, and checks its own claims before anyone
acts on them. Built on Ecuador's national child malnutrition survey (ENDI, round 1,
2022-2023), deployable on Google Cloud, with storage on GCS or Amazon S3 and three
interchangeable LLM providers (Gemini on Vertex AI, OpenAI, Claude).

![Stunting by province](docs/figures/province_map.png)

## Origin and authorship

The scorecard idea won the REDNI child-malnutrition challenge in October 2023, as a
proposal by a team of two: a social worker records a handful of answers about a
family, each answer adds points, and the total (0-100) places the child in a
high, medium or low risk tier, each tied to a package of public services. A
scorecard was chosen over black-box models on purpose: decisions about who
receives public aid have to be explainable to the people affected.

**The ideas come from that 2023 team proposal; all the code in this repository was
written from scratch by me in 2026.** No code from the 2023 proposal is reused. The
rebuild goes beyond the original: the outcome now follows the official definition
and is validated against INEC, the evaluation is honest about what can be predicted
before a home visit, the score is audited for fairness, and an LLM layer turns each
score into a verified visit sheet.

## What it does

| Layer | What it does | Where |
|---|---|---|
| **Scoring study** | Stunting outcome with the WHO Child Growth Standards, model comparison with grouped cross-validation, fairness audit, scorecard artifact | `src/scoring/` |
| **Policy RAG** | Ecuador's intersectoral plan chunked, embedded and searched; answers cite each excerpt as `[S1]`, `[S2]` | `src/ingestion/`, `src/retrieval/` |
| **Structured extraction** | The LLM extracts the catalogue of services from the plan into a validated schema | `src/ingestion/ingestion.py` |
| **Visit sheet agent** | Score + retrieved excerpts -> LLM-written sheet -> verifier that flags invented factors, wrong numbers and unsupported services | `src/agent/` |
| **LLM evaluation** | Extraction scored against the services listed by hand in 2023; explanation parity across ethnic groups | `src/evaluation/` |
| **API** | FastAPI service with IAP-verified identities, roles, rate limits and security headers | `src/app.py`, `src/api/` |
| **Cloud** | Cloud Run job + service, Secret Manager, Cloud SQL + pgvector; storage on GCS, S3 or a local folder | `deployment/`, `src/implementations/` |

## Results of the scoring study

### The outcome matches the official statistics

Stunting is a height-for-age z-score below -2 against the WHO standards, with the
WHO correction for children measured standing or lying and its plausibility limits.

| Stunting prevalence (survey-weighted) | This repository | INEC (published) |
|---|---|---|
| Children under 2, national | 20.3% | 20.1% |
| Indigenous children under 2 | 34.1% | 33.4% |
| Afro-Ecuadorian children under 2 | 15.7% | 15.7% |
| Rural Sierra, children under 2 | 27.7% | 27.7% |

INEC figures: [5 September 2023 release](https://www.ecuadorencifras.gob.ec/institucional/primera-encuesta-especializada-revela-que-el-20-1-de-los-ninos-en-ecuador-padecen-de-desnutricion-cronica-infantil/).

### Model comparison

21,524 children under five; five folds grouped by primary sampling unit, so no
community is in both training and test data.

| Model | AUC | Gini | Brier |
|---|---|---|---|
| 2023 design (uses height and weight) | 0.872 | 0.743 | 0.099 |
| **Scorecard** (information available before the visit) | **0.671** | **0.341** | **0.136** |
| Scorecard without ethnicity | 0.664 | 0.328 | 0.137 |
| Gradient boosting (same information) | 0.662 | 0.324 | 0.138 |

* **The 2023 accuracy was inflated.** A model that sees the child's height is
  mostly reading the answer; with only pre-visit information the honest Gini is 0.34.
* **Interpretability costs nothing here.** The 100-point scorecard matches or
  beats gradient boosting and is well calibrated across every risk decile.

![Calibration](docs/figures/calibration.png)

### Who the programme reaches

With a high-risk tier sized for 20% of children, removing ethnicity from the
score, often proposed as the "fair" option, changes who is visited first:

| Stunted children reached by the high tier | With ethnicity | Without ethnicity |
|---|---|---|
| Indigenous (38% stunted) | 91% | 72% |
| Mestizo (16%) | 28% | 30% |
| Afro-Ecuadorian (11%) | 11% | 34% |
| Montubio (13%) | 3% | 24% |

![Recall by ethnicity](docs/figures/recall_by_ethnicity.png)

Without ethnicity the model under-predicts stunting for Indigenous children
(29.5% predicted vs 38.3% observed); with it, almost none of the stunted Montubio
and Afro-Ecuadorian children reach the high tier. Neither option is neutral, and
the study makes the trade-off measurable instead of hiding it.

![Top points](docs/figures/scorecard_top_points.png)

## The LLM layer

```
policy PDFs ──► chunks (~400 words, page kept) ──► embeddings ──► pgvector
                    │
                    └─► structured extraction ──► intervention catalogue (JSON)

household answers ──► scorecard artifact ──► score, tier, top factors
                                    │
            retrieved excerpts ─────┼──► LLM writes the visit sheet (schema-constrained)
                                    │
                                    └──► verifier: factors, points, citations, services
```

* **The numbers never come from the model.** The score, the tier and every
  factor's points come from the scorecard; the LLM only explains them and picks
  services from the retrieved excerpts.
* **Every claim is checked.** `verify_sheet` flags a factor that was not scored,
  points that differ from the scorecard, a citation to an excerpt that was not
  provided and a service that does not appear in its cited excerpt. Answers to
  free questions are rejected if they cite a source that was not retrieved.
* **Schema-constrained output on every provider.** Gemini through
  `response_schema`, OpenAI through strict JSON schema, Claude through
  `output_config.format`, all validated again with Pydantic.
* **No family data reaches a model.** A request carries only the scorecard
  answers (no names or ID numbers are accepted), and the prompt only the scored
  levels and their points. The documents sent to the models are public.

### Evaluations

`python -m src.job evaluate` runs, for the configured provider:

1. **Extraction against ground truth.** In 2023 the services of the plan were
   listed by hand; the LLM extraction from the same PDF is scored for precision,
   recall and tier accuracy.
2. **Explanation parity.** Visit sheets for households identical except for
   ethnicity are compared for length, coverage, faithfulness and whether the
   summary names the group, which the prompt forbids.

Results are written to `artifacts/llm_evaluation_<provider>.json`, one file per
provider, so Gemini, GPT and Claude can be compared on the same task.

## Configuration

Everything is selected with environment variables (`.env` locally, a JSON secret
in Secret Manager in the cloud; see `.env.example`):

| Setting | Options |
|---|---|
| `STORAGE_BACKEND` | `gcs` (Google Cloud Storage), `s3` (Amazon S3), `local` |
| `LLM_PROVIDER` | `vertex` (Gemini), `openai`, `claude` |
| `EMBEDDING_PROVIDER` | `vertex`, `openai` (768 dimensions) |
| `VECTOR_BACKEND` | `pgvector` (Cloud SQL for PostgreSQL), `memory` |

Every external call has a timeout, retries on transient errors and a circuit
breaker per provider (`src/utils/resilience.py`). Logs are JSON lines with a
Correlation ID per request or job run, a span per retrieval, embedding and LLM
call, and token usage per call.

## Repository layout

```
├── main.py                      local API server (uvicorn)
├── Dockerfile                   multi-stage, non-root, healthcheck
├── deployment/
│   ├── prod_lin.sh              Cloud Run job (study | documents | evaluate)
│   └── prod_service.sh          Cloud Run service behind IAP
├── sql/001_chunks.sql           pgvector table and HNSW index
└── src/
    ├── app.py, conf.py          FastAPI app; configuration and dependency injection
    ├── interfaces.py            StorageHandler, LLMClient, EmbeddingClient, VectorStore
    ├── implementations/         GCS, S3, local · Gemini, OpenAI, Claude · pgvector, memory
    ├── job.py                   job entrypoint
    ├── scoring/                 survey, WHO z-scores, features, scorecard, study, artifact
    ├── ingestion/, retrieval/   PDF chunking, extraction, grounded answers
    ├── agent/                   visit sheet and verifier
    ├── evaluation/              LLM evaluations
    ├── api/                     endpoints; auth, errors, CORS, rate limits, headers
    ├── prompts/                 one Markdown template per call site
    └── tests/                   101 tests, no cloud or model calls
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # choose backends and providers

# Place the ENDI person file at data/storage/survey/ (see data sources below)
python -m src.job study --figures-dir docs/figures
python -m src.job documents                # needs the policy PDFs and an LLM provider
python main.py                             # API on http://localhost:8080/docs

pytest --cov=src                           # 101 tests, 92% coverage
ruff check src && mypy src                 # lint and strict typing
```

Deploying to Google Cloud: create the bucket, the Cloud SQL instance (apply
`sql/001_chunks.sql`), the JSON secret and a least-privilege service account,
then run `deployment/prod_lin.sh` and `deployment/prod_service.sh`.

## Data sources

Nothing in `data/` is tracked by git.

| File | Source |
|---|---|
| ENDI round 1 person file (`BDD_ENDI_R1_f1_personas.dta`) | INEC, *Encuesta Especializada sobre Desnutrición Infantil*: https://www.ecuadorencifras.gob.ec/ |
| *Plan Estratégico Intersectorial para la Prevención y Reducción de la Desnutrición Crónica Infantil* (PDF) | Government of Ecuador |
| WHO length/height-for-age LMS table | Downloaded automatically from WHO's [`anthro`](https://github.com/WorldHealthOrganization/anthro) package, pinned commit |
| Province boundaries (map only) | Humanitarian Data Exchange |

ENDI microdata contain child-level health records and are redistributed only by
INEC under its own terms; tests run on synthetic data.

## Limitations

* Cross-sectional data: the score ranks risk; it says nothing about causes or
  about which intervention works.
* ENDI publishes survey weights normalized to mean 1, so results are weighted
  shares, not population counts.
* The 20%/30% tier sizes are an assumed programme capacity.
* The visit-sheet verifier checks consistency with the data and the excerpts,
  not clinical correctness; sheets are decision support for trained staff.
* Next step: ENDI rounds 2 and 3 allow a temporal validation, the real test for a
  tool meant to be used on future families.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
