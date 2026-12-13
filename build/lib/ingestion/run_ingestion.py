"""Entry point: ``python -m ingestion.run_ingestion [--force]``."""

from __future__ import annotations

import argparse
import logging

from common.logging_setup import setup_logging
from ingestion import sources

log = logging.getLogger(__name__)


def main(force: bool = False) -> None:
    """Run every ingestion step. A failing optional source does not stop the rest."""
    setup_logging()
    sources.ingest_crop_apy(force)
    sources.ingest_imd_state_daily(force)
    sources.ingest_cpi_mospi(force)
    sources.locate_imd_subdivision()
    try:
        sources.ingest_open_meteo()
    except Exception as exc:  # recent weather is optional for Phase 1
        log.error("Open-Meteo ingestion failed (non-fatal): %s", exc)
    log.info("Ingestion complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if files exist")
    main(parser.parse_args().force)
