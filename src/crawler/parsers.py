"""BeautifulSoup parsers for Bangumi rank and comment pages."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup

SUBJECT_ID_RE = re.compile(r"/subject/(\d+)")
USER_ID_RE = re.compile(r"/user/([^/?#]+)")
RANK_RE = re.compile(r"Rank\s*(\d+)", re.I)
RATING_COUNT_RE = re.compile(r"(\d+)\s*人评分")
STARS_RE = re.compile(r"stars(\d+)")


@dataclass
class WorkRankItem:
    subject_id: int
    rank: int
    title_cn: Optional[str]
    title_original: Optional[str]
    summary_line: Optional[str]
    rating_score: Optional[float]
    rating_count: Optional[int]
    subject_url: str


@dataclass
class CommentItem:
    source_comment_id: str
    subject_id: int
    user_name: Optional[str]
    user_id: Optional[str]
    user_rating: Optional[float]
    text: str
    created_at_text: Optional[str]
    page_no: int
    source_url: str
    raw_html: Optional[str] = None


def _extract_subject_id(href: Optional[str]) -> Optional[int]:
    if not href:
        return None
    m = SUBJECT_ID_RE.search(href)
    return int(m.group(1)) if m else None


def parse_top_rank_page(html: str, base_url: str = "https://bangumi.tv") -> list[WorkRankItem]:
    soup = BeautifulSoup(html, "lxml")
    items: list[WorkRankItem] = []

    # Primary: ul#browserItemList > li.item
    li_nodes = soup.select("ul#browserItemList > li.item")
    if not li_nodes:
        # Fallback: any li with subject link
        li_nodes = soup.select("li.item")

    for li in li_nodes:
        link = li.select_one("a.subjectCover[href*='/subject/']") or li.select_one("h3 a[href*='/subject/']")
        if not link:
            continue
        href = link.get("href", "")
        subject_id = _extract_subject_id(href)
        if subject_id is None:
            continue

        rank_el = li.select_one(".rank") or li.find(class_=re.compile(r"rank", re.I))
        rank = None
        if rank_el:
            m = RANK_RE.search(rank_el.get_text())
            if m:
                rank = int(m.group(1))
        if rank is None:
            rank_text = li.get_text()
            m = RANK_RE.search(rank_text)
            rank = int(m.group(1)) if m else len(items) + 1

        title_a = li.select_one("h3 a.l") or li.select_one("h3 a")
        title_cn = title_a.get_text(strip=True) if title_a else None
        title_orig_el = li.select_one("h3 small.grey")
        title_original = title_orig_el.get_text(strip=True) if title_orig_el else None

        summary_el = li.select_one(".info.tip") or li.select_one(".info")
        summary_line = summary_el.get_text(strip=True) if summary_el else None

        rating_score = None
        rating_count = None
        rate_el = li.select_one(".rateInfo") or li.select_one(".rating")
        if rate_el:
            fade = rate_el.select_one(".fade") or rate_el.select_one("span")
            if fade:
                try:
                    rating_score = float(fade.get_text(strip=True))
                except ValueError:
                    pass
            tip = rate_el.select_one(".tip_j") or rate_el
            m = RATING_COUNT_RE.search(tip.get_text())
            if m:
                rating_count = int(m.group(1))

        subject_url = href if href.startswith("http") else f"{base_url.rstrip('/')}{href}"
        items.append(
            WorkRankItem(
                subject_id=subject_id,
                rank=rank,
                title_cn=title_cn,
                title_original=title_original,
                summary_line=summary_line,
                rating_score=rating_score,
                rating_count=rating_count,
                subject_url=subject_url,
            )
        )

    # Deduplicate by subject_id, keep first rank
    seen: set[int] = set()
    unique: list[WorkRankItem] = []
    for item in sorted(items, key=lambda x: x.rank or 9999):
        if item.subject_id not in seen:
            seen.add(item.subject_id)
            unique.append(item)
    return unique


def _parse_user_rating(star_el) -> Optional[float]:
    if not star_el:
        return None
    classes = " ".join(star_el.get("class", []))
    m = STARS_RE.search(classes)
    if m:
        return float(m.group(1))
    return None


def make_text_hash(
    source_site: str,
    subject_id: int,
    user_name: Optional[str],
    text: str,
    created_at_text: Optional[str],
) -> str:
    raw = f"{source_site}|{subject_id}|{user_name or ''}|{text}|{created_at_text or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_source_comment_id(
    subject_id: int,
    user_name: Optional[str],
    text: str,
    created_at_text: Optional[str],
) -> str:
    raw = f"{subject_id}|{user_name or ''}|{text}|{created_at_text or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def parse_comments_page(
    html: str,
    subject_id: int,
    page_no: int,
    source_url: str,
    source_site: str = "bangumi",
) -> list[CommentItem]:
    soup = BeautifulSoup(html, "lxml")
    items: list[CommentItem] = []

    comment_nodes = soup.select("#comment_box > .item.clearit")
    if not comment_nodes:
        comment_nodes = soup.select("#comment_box .item") or soup.select(".item.clearit")

    for node in comment_nodes:
        text_block = node.select_one(".text") or node
        user_link = text_block.select_one("a.l[href*='/user/']") or text_block.select_one("a[href*='/user/']")
        user_name = user_link.get_text(strip=True) if user_link else None
        user_id = None
        if user_link and user_link.get("href"):
            m = USER_ID_RE.search(user_link["href"])
            if m:
                user_id = m.group(1)

        star_el = node.select_one(".starlight") or text_block.select_one("[class*='stars']")
        user_rating = _parse_user_rating(star_el)

        time_el = text_block.select_one("small.grey") or text_block.select_one("small")
        created_at_text = time_el.get_text(strip=True) if time_el else None

        p_el = text_block.select_one("p")
        if p_el:
            text = p_el.get_text(strip=True)
        else:
            # Remove user line and time from text block
            text = text_block.get_text("\n", strip=True)
            if user_name and text.startswith(user_name):
                text = text[len(user_name):].strip()
            if created_at_text and created_at_text in text:
                text = text.replace(created_at_text, "").strip()

        if not text or len(text) < 2:
            continue

        node_id = node.get("id")
        if node_id:
            source_comment_id = node_id
        else:
            source_comment_id = make_source_comment_id(subject_id, user_name, text, created_at_text)

        items.append(
            CommentItem(
                source_comment_id=source_comment_id,
                subject_id=subject_id,
                user_name=user_name,
                user_id=user_id,
                user_rating=user_rating,
                text=text,
                created_at_text=created_at_text,
                page_no=page_no,
                source_url=source_url,
                raw_html=str(node),
            )
        )

    return items
