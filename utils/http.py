"""
utils/http.py
─────────────────────────────────────────────────────────────────────────────
Thin wrapper around requests with retry logic, rate-limit backoff, and
consistent error handling.  All connectors use fetch() instead of calling
requests.get() directly.
"""

import time
import requests
from typing import Any, Optional
from config import get_logger

logger = get_logger(__name__)

DEFAULT_TIMEOUT = 30          # seconds per request
MAX_RETRIES     = 3
BACKOFF_BASE    = 2           # exponential: 2s, 4s, 8s


def fetch(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = MAX_RETRIES,
) -> Any:
    """
    GET `url` with query `params`, returning parsed JSON.
    Retries on 429 (rate-limit) and 5xx with exponential back-off.
    Raises RuntimeError on unrecoverable failure.
    """
    attempt = 0
    while attempt <= retries:
        try:
            resp = requests.get(
                url, params=params, headers=headers or {}, timeout=timeout
            )

            if resp.status_code == 429:
                wait = BACKOFF_BASE ** attempt
                logger.warning("Rate-limited by %s — waiting %ss", url, wait)
                time.sleep(wait)
                attempt += 1
                continue

            if resp.status_code >= 500:
                wait = BACKOFF_BASE ** attempt
                logger.warning("Server error %s from %s — retrying in %ss",
                               resp.status_code, url, wait)
                time.sleep(wait)
                attempt += 1
                continue

            resp.raise_for_status()
            return resp.json()

        except requests.exceptions.Timeout:
            logger.warning("Timeout on %s (attempt %s/%s)", url, attempt + 1, retries)
            attempt += 1
            time.sleep(BACKOFF_BASE ** attempt)

        except requests.exceptions.ConnectionError as exc:
            logger.error("Connection error on %s: %s", url, exc)
            raise RuntimeError(f"Cannot reach {url}") from exc

    raise RuntimeError(f"Exhausted {retries} retries for {url}")


def fetch_paginated(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    page_param: str = "$offset",
    limit_param: str = "$limit",
    page_size: int = 1000,
    max_records: Optional[int] = None,
) -> list[dict]:
    """
    Iterate Socrata-style pagination ($offset / $limit) and return
    all records as a flat list.
    """
    all_records: list[dict] = []
    offset = 0
    p = dict(params or {})
    p[limit_param] = page_size

    while True:
        p[page_param] = offset
        logger.debug("Fetching %s offset=%s", url, offset)
        batch = fetch(url, params=p, headers=headers)

        if not batch:
            break

        all_records.extend(batch)
        offset += page_size

        if max_records and len(all_records) >= max_records:
            all_records = all_records[:max_records]
            break

        if len(batch) < page_size:
            # Last page
            break

    logger.info("Fetched %s total records from %s", len(all_records), url)
    return all_records
