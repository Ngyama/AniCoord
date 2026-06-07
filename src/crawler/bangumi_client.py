"""HTTP client for Bangumi HTML and API requests."""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Any, Optional

import requests

from src.config import (
    CRAWLER_MAX_RETRIES,
    CRAWLER_TIMEOUT,
    USER_AGENT,
)
from src.db import log_crawl, utc_now_iso

logger = logging.getLogger(__name__)

CAPTCHA_PATTERN = re.compile(r"captcha|验证码|verify", re.I)


class SkipError(Exception):
    """Raised when request should not be retried (403, 429, captcha)."""


class BangumiClient:
  def __init__(
      self,
      conn=None,
      sleep_min: float = 2.0,
      sleep_max: float = 5.0,
      retries: int = CRAWLER_MAX_RETRIES,
      timeout: int = CRAWLER_TIMEOUT,
      user_agent: str = USER_AGENT,
  ):
      self.conn = conn
      self.sleep_min = sleep_min
      self.sleep_max = sleep_max
      self.retries = retries
      self.timeout = timeout
      self.session = requests.Session()
      self.session.headers.update({"User-Agent": user_agent})

  def _sleep(self) -> None:
      delay = random.uniform(self.sleep_min, self.sleep_max)
      logger.debug("Sleeping %.2fs before request", delay)
      time.sleep(delay)

  def _check_blocked(self, response: requests.Response) -> None:
      if response.status_code in (403, 429):
          raise SkipError(f"HTTP {response.status_code} - blocked or rate limited")
      text_sample = (response.text or "")[:2000]
      if CAPTCHA_PATTERN.search(text_sample):
          raise SkipError("Captcha detected in response")

  def _log(
      self,
      url: str,
      request_type: str,
      status_code: Optional[int],
      success: bool,
      error_message: Optional[str] = None,
      retry_count: int = 0,
  ) -> None:
      if self.conn is None:
          return
      log_crawl(
          self.conn,
          url=url,
          request_type=request_type,
          status_code=status_code,
          success=success,
          error_message=error_message,
          retry_count=retry_count,
      )

  def request(
      self,
      method: str,
      url: str,
      request_type: str = "html",
      **kwargs: Any,
  ) -> requests.Response:
      kwargs.setdefault("timeout", self.timeout)
      last_error: Optional[str] = None
      total_attempts = self.retries + 1

      for attempt in range(total_attempts):
          self._sleep()
          try:
              resp = self.session.request(method, url, **kwargs)
              self._check_blocked(resp)
              resp.raise_for_status()
              self._log(url, request_type, resp.status_code, True, retry_count=attempt)
              return resp
          except SkipError as e:
              last_error = str(e)
              logger.warning("Skip %s: %s", url, last_error)
              self._log(url, request_type, None, False, last_error, attempt)
              raise
          except requests.RequestException as e:
              last_error = str(e)
              status = getattr(getattr(e, "response", None), "status_code", None)
              logger.warning(
                  "Request failed (attempt %d/%d): %s - %s",
                  attempt + 1, total_attempts, url, e,
              )
              self._log(url, request_type, status, False, last_error, attempt)
              if attempt < self.retries:
                  # Exponential backoff: 2, 4, 8, 16, 32, 64s (capped at 60).
                  backoff = min(60.0, 2.0 * (2 ** attempt))
                  time.sleep(backoff)
              else:
                  raise

      raise requests.RequestException(last_error or "Unknown error")

  def get_html(self, url: str, **kwargs: Any) -> str:
      resp = self.request("GET", url, request_type="html", **kwargs)
      # Bangumi HTML is UTF-8 (<meta charset="utf-8">). Do not use apparent_encoding:
      # it often mis-detects ISO-8859-1 on page 1 and corrupts Chinese text.
      return resp.content.decode("utf-8")

  def get_json(self, url: str, **kwargs: Any) -> dict[str, Any]:
      headers = kwargs.pop("headers", {})
      headers.setdefault("Accept", "application/json")
      resp = self.request("GET", url, request_type="api", headers=headers, **kwargs)
      return resp.json()
