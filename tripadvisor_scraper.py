"""Tripadvisor restaurant reviews scraper.

This module provides a CLI and reusable scraper class that downloads
reviews from a TripAdvisor restaurant page.  The scraper uses the
mobile rendering of the site (``?m=66824``) because it is less likely to
trigger bot protection challenges and exposes a JSON payload that contains
all reviews rendered on the page.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import ParseResult, parse_qsl, urlencode, urlsplit, urlunsplit, unquote

import requests
from requests import Session
from requests.adapters import HTTPAdapter
import urllib3
from urllib3.exceptions import InsecureRequestWarning
from urllib3.util import Retry

# TripAdvisor blocks generic scripts.  A realistic mobile User-Agent keeps access stable.
MOBILE_USER_AGENT = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15A372 Safari/604.1"
)
MOBILE_QUERY_VALUE = "66824"
DEFAULT_TIMEOUT = 30  # seconds


class TripAdvisorScraperError(RuntimeError):
    """Raised when scraping fails."""


@dataclass
class Review:
    """Normalized representation of a TripAdvisor review."""

    review_id: int
    title: Optional[str]
    rating: Optional[int]
    text: str
    language: Optional[str]
    published_date: Optional[str]
    travel_date: Optional[str]
    trip_type: Optional[str]
    username: Optional[str]
    user_location: Optional[str]
    helpful_votes: Optional[int]
    url: Optional[str]
    location_name: Optional[str]
    location_id: Optional[int]

    @classmethod
    def from_raw(cls, review: Dict) -> "Review":
        """Build a :class:`Review` from the raw TripAdvisor JSON object."""

        user_profile = review.get("userProfile") or {}
        hometown = user_profile.get("hometown") or {}
        hometown_location = hometown.get("location") or {}

        location = review.get("location") or {}

        return cls(
            review_id=review.get("id"),
            title=review.get("title"),
            rating=review.get("rating"),
            text=review.get("text", "").strip(),
            language=review.get("language"),
            published_date=review.get("publishedDate"),
            travel_date=(review.get("tripInfo") or {}).get("stayDate"),
            trip_type=(review.get("tripInfo") or {}).get("tripType"),
            username=user_profile.get("displayName") or review.get("username"),
            user_location=hometown_location.get("name") or hometown.get("fallbackString"),
            helpful_votes=review.get("helpfulVotes"),
            url=review.get("absoluteUrl") or _build_absolute_url(review.get("url")),
            location_name=location.get("name"),
            location_id=location.get("locationId"),
        )

    def as_dict(self) -> Dict[str, Optional[str]]:
        """Return a dictionary that is convenient for JSON/CSV serialization."""

        return {
            "review_id": self.review_id,
            "title": self.title,
            "rating": self.rating,
            "text": self.text,
            "language": self.language,
            "published_date": self.published_date,
            "travel_date": self.travel_date,
            "trip_type": self.trip_type,
            "username": self.username,
            "user_location": self.user_location,
            "helpful_votes": self.helpful_votes,
            "url": self.url,
            "location_name": self.location_name,
            "location_id": self.location_id,
        }


def _build_absolute_url(relative_url: Optional[str]) -> Optional[str]:
    if not relative_url:
        return None
    if relative_url.startswith("http"):
        return relative_url
    return f"https://www.tripadvisor.com{relative_url}"


class TripAdvisorScraper:
    """Scrape TripAdvisor restaurant reviews."""

    def __init__(
        self,
        *,
        session: Optional[Session] = None,
        verify_ssl: bool = False,
        request_timeout: int = DEFAULT_TIMEOUT,
        request_delay: float = 0.0,
    ) -> None:
        self.session = session or self._create_session()
        self.verify_ssl = verify_ssl
        self.request_timeout = request_timeout
        self.request_delay = request_delay

        if not verify_ssl:
            urllib3.disable_warnings(InsecureRequestWarning)

    @staticmethod
    def _create_session() -> Session:
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": MOBILE_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/*,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Connection": "keep-alive",
            }
        )

        # A retry strategy makes the scraper more resilient to transient errors.
        retry = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    def scrape_reviews(
        self,
        restaurant_url: str,
        *,
        limit: Optional[int] = None,
    ) -> Dict:
        """Scrape reviews for ``restaurant_url``.

        Parameters
        ----------
        restaurant_url:
            Canonical TripAdvisor restaurant review page URL.
        limit:
            Optional number of reviews to stop after. ``None`` means download
            every available review.

        Returns
        -------
        dict
            A payload containing metadata and normalized review dictionaries.
        """

        normalized_url = self._normalize_url(restaurant_url)
        page_offset = 0
        reviews: List[Review] = []
        total_count: Optional[int] = None
        page_size: Optional[int] = None
        iteration = 0

        while True:
            page_url = self._build_page_url(normalized_url, page_offset)
            html = self._fetch(page_url)
            review_payload = self._extract_reviews_from_html(html)
            batch = [Review.from_raw(item) for item in review_payload.get("reviews", [])]

            if total_count is None:
                total_count = review_payload.get("totalCount")
            if page_size is None:
                page_size = len(batch) or 15  # fall back to default page size

            if not batch:
                # Stop if TripAdvisor returns an empty page (end of pagination).
                break

            for review in batch:
                reviews.append(review)
                if limit is not None and len(reviews) >= limit:
                    return self._build_result(normalized_url, reviews, total_count)

            page_offset += page_size
            iteration += 1

            if total_count is not None and page_offset >= total_count:
                break

            if self.request_delay:
                time.sleep(self.request_delay)

            # Safety valve: avoid infinite loops caused by unexpected payloads.
            if iteration > 10000:
                raise TripAdvisorScraperError("Too many pagination iterations; aborting.")

        return self._build_result(normalized_url, reviews, total_count)

    def _build_result(self, url: str, reviews: List[Review], total_count: Optional[int]) -> Dict:
        reviews_list = [review.as_dict() for review in reviews]
        location_name = reviews[0].location_name if reviews else None
        location_id = reviews[0].location_id if reviews else None
        return {
            "source_url": url,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "review_count": len(reviews_list),
            "total_available_reviews": total_count,
            "restaurant": {
                "name": location_name,
                "location_id": location_id,
            },
            "reviews": reviews_list,
        }

    def _fetch(self, url: str) -> str:
        try:
            response = self.session.get(url, timeout=self.request_timeout, verify=self.verify_ssl)
        except requests.RequestException as exc:
            raise TripAdvisorScraperError(f"Failed to request {url!r}: {exc}") from exc

        if response.status_code != 200:
            raise TripAdvisorScraperError(
                f"Unexpected HTTP status {response.status_code} for {url}."
            )
        return response.text

    def _extract_reviews_from_html(self, html: str) -> Dict:
        decoded = self._decode_response(html)
        marker = '"reviewListPage"'
        start = decoded.find(marker)
        if start == -1:
            raise TripAdvisorScraperError("Could not locate review data in the page. The layout may have changed.")

        start_brace = decoded.find('{', start)
        if start_brace == -1:
            raise TripAdvisorScraperError("Malformed review data: missing opening brace.")

        depth = 0
        end = None
        for idx, char in enumerate(decoded[start_brace:], start_brace):
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break
        if end is None:
            raise TripAdvisorScraperError("Malformed review data: could not find closing brace.")

        json_str = decoded[start_brace:end]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as exc:
            preview = json_str[:2000]
            raise TripAdvisorScraperError(
                f"Unable to decode review JSON. A snippet of the payload: {preview!r}"
            ) from exc

    @staticmethod
    def _decode_response(html: str) -> str:
        # TripAdvisor embeds JSON inside strings that are HTML entity encoded and
        # escaped multiple times.  Decoding twice is sufficient to reconstruct the
        # raw JSON structure we need.
        first = unquote(html)
        second = first.encode("utf-8", errors="ignore").decode("unicode_escape")
        return second.encode("utf-8", errors="ignore").decode("unicode_escape")

    @staticmethod
    def _normalize_url(url: str) -> str:
        parts = urlsplit(url)
        if not parts.scheme or not parts.netloc:
            raise TripAdvisorScraperError("The provided URL must include scheme (https://).")
        if "tripadvisor." not in parts.netloc:
            raise TripAdvisorScraperError("The provided URL is not a TripAdvisor domain.")
        return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, parts.fragment))

    @staticmethod
    def _build_page_url(url: str, offset: int) -> str:
        parts: ParseResult = urlsplit(url)
        path = parts.path
        path = _strip_offset_from_path(path)
        if offset:
            path = path.replace("-Reviews-", f"-Reviews-or{offset}-", 1)

        query_params = dict(parse_qsl(parts.query, keep_blank_values=True))
        query_params["m"] = MOBILE_QUERY_VALUE
        new_query = urlencode(query_params, doseq=True)
        return urlunsplit((parts.scheme, parts.netloc, path, new_query, parts.fragment))


def _strip_offset_from_path(path: str) -> str:
    return re.sub(r"-Reviews-or\d+-", "-Reviews-", path)


def _write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def _write_csv(path: Path, reviews: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "review_id",
        "title",
        "rating",
        "text",
        "language",
        "published_date",
        "travel_date",
        "trip_type",
        "username",
        "user_location",
        "helpful_votes",
        "url",
        "location_name",
        "location_id",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in reviews:
            writer.writerow(row)


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download TripAdvisor restaurant reviews.")
    parser.add_argument("url", help="TripAdvisor restaurant review URL")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("reviews.json"),
        help="Destination file. Defaults to reviews.json in the current directory.",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=("json", "csv"),
        default="json",
        help="Output format (json or csv). Default: json.",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="Maximum number of reviews to download. Defaults to all available reviews.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay (in seconds) between requests when paginating.",
    )
    parser.add_argument(
        "--verify-ssl",
        action="store_true",
        help="Enable TLS certificate verification. Disabled by default because TripAdvisor's certificate chain may"
        " trigger verification errors in minimal environments.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_argument_parser()
    args = parser.parse_args(argv)

    scraper = TripAdvisorScraper(
        verify_ssl=args.verify_ssl,
        request_delay=args.delay,
    )

    try:
        payload = scraper.scrape_reviews(args.url, limit=args.limit)
    except TripAdvisorScraperError as exc:
        parser.error(str(exc))
        return 2  # pragma: no cover (parser.error raises SystemExit)

    if args.format == "json":
        _write_json(args.output, payload)
    else:
        _write_csv(args.output, payload["reviews"])

    print(
        f"Saved {payload['review_count']} reviews to {args.output} "
        f"(total available: {payload.get('total_available_reviews')})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
