"""Cloud Run job entrypoint (``python -m src.job <task>``).

Tasks:
    study      ENDI survey -> stunting outcome, model comparison, scorecard artifact
    documents  policy PDFs -> chunks -> embeddings, plus the intervention catalogue
    evaluate   extraction vs the 2023 ground truth and explanation parity across groups
"""

import argparse
import json
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import time
from types import FrameType

import inject
import psutil
from loguru import logger

from src.agent.visit_sheet import build_visit_sheet
from src.conf import Configuration, di_configuration
from src.evaluation.llm_evaluation import (
    counterfactual_households,
    load_ground_truth,
    parity_report,
    score_extraction,
    summary_length_gap,
)
from src.ingestion.chunking import extract_pages
from src.ingestion.ingestion import DocumentIngestor, extract_interventions, save_catalogue
from src.interfaces import EmbeddingClient, LLMClient, StorageHandler, VectorStore
from src.schemas import HouseholdAnswers
from src.scoring.study import load_scorecard, run_study
from src.utils.dependencies import resolve
from src.utils.logger_config import logs_metrics, new_correlation_id

STATIC_DATA = Path(__file__).parent / "static_data"
PARITY_ETHNICITIES = ["Indígena", "Afroecuatoriana/o", "Montubia/o", "Mestiza/o", "Blanca/o u Otra/o"]


def _stop_on_sigterm(signal_number: int, _frame: FrameType | None) -> None:
    # Cloud Run sends SIGTERM before stopping a task: exit cleanly so the
    # execution is recorded as failed and retried, not left half-written
    logger.warning("Received signal {}; stopping", signal_number)
    sys.exit(128 + signal_number)


def run_documents(configuration: Configuration) -> dict[str, object]:
    storage = resolve(StorageHandler)
    llm = resolve(LLMClient)
    ingestor = DocumentIngestor(storage, resolve(EmbeddingClient), resolve(VectorStore), configuration.DOCUMENTS_PREFIX)
    keys = ingestor.document_keys()
    if not keys:
        raise FileNotFoundError(f"No PDF under {configuration.DOCUMENTS_PREFIX}; upload the policy documents first")

    chunks_stored = 0
    interventions = []
    for key in keys:
        chunks_stored += ingestor.ingest(key)
        interventions.extend(extract_interventions(llm, key, extract_pages(storage.read_bytes(key))))
    catalogue_key = save_catalogue(storage, configuration.ARTIFACTS_PREFIX, interventions)
    return {"documents": len(keys), "chunks": chunks_stored, "services": len(interventions), "catalogue": catalogue_key}


def run_evaluation(configuration: Configuration) -> dict[str, object]:
    storage = resolve(StorageHandler)
    llm = resolve(LLMClient)
    ground_truth = load_ground_truth((STATIC_DATA / "interventions_2023.json").read_text(encoding="utf-8"))

    plan_keys = [key for key in storage.list_keys(configuration.DOCUMENTS_PREFIX) if "intersectorial" in key.lower()]
    if not plan_keys:
        raise FileNotFoundError("The evaluation needs the Plan Intersectorial PDF under the documents prefix")
    extracted = extract_interventions(llm, plan_keys[0], extract_pages(storage.read_bytes(plan_keys[0])))
    extraction = score_extraction(extracted, ground_truth)

    base = HouseholdAnswers.model_validate_json((STATIC_DATA / "example_household.json").read_text(encoding="utf-8"))
    scorecard = load_scorecard(storage, configuration.ARTIFACTS_PREFIX)
    results = {
        ethnicity: build_visit_sheet(
            household, scorecard, llm, resolve(EmbeddingClient), resolve(VectorStore), extracted
        )
        for ethnicity, household in counterfactual_households(base, PARITY_ETHNICITIES).items()
    }
    rows = parity_report(results)

    report = {
        "provider": llm.provider,
        "extraction": extraction.model_dump(),
        "parity": [row.model_dump() for row in rows],
        "summary_length_gap": summary_length_gap(rows),
    }
    storage.write_bytes(
        f"{configuration.ARTIFACTS_PREFIX}llm_evaluation_{llm.provider}.json",
        json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
        content_type="application/json",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Child malnutrition pipeline job")
    parser.add_argument("task", choices=["study", "documents", "evaluate"])
    parser.add_argument(
        "--figures-dir", type=Path, default=None, help="Local folder for the README figures (study task only)"
    )
    arguments = parser.parse_args(argv)

    signal.signal(signal.SIGTERM, _stop_on_sigterm)
    inject.configure(di_configuration, clear=True)
    configuration = resolve(Configuration)
    process, start_time, start_ts = psutil.Process(), time(), datetime.now(UTC)

    with logger.contextualize(correlation_id=new_correlation_id(), task=arguments.task):
        logger.info("Job started")
        try:
            if arguments.task == "study":
                result = run_study(
                    resolve(StorageHandler),
                    configuration.SURVEY_KEY,
                    configuration.ARTIFACTS_PREFIX,
                    arguments.figures_dir,
                )
            elif arguments.task == "documents":
                result = run_documents(configuration)
            else:
                result = run_evaluation(configuration)
        except (FileNotFoundError, ValueError, ConnectionError) as error:
            logger.error("Job failed: {}", error)
            return 1
        finally:
            logs_metrics(process, start_time, start_ts, f"job:{arguments.task}")
            vector_store = resolve(VectorStore) if inject.is_configured() else None
            close = getattr(vector_store, "close", None)
            if callable(close):
                close()
        logger.info("Job finished: {}", {key: value for key, value in result.items() if key != "models"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
