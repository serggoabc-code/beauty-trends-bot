#!/usr/bin/env python3
"""Ежедневный Telegram-дайджест трендов и креативного маркетинга для D2C-бренда уходовой косметики."""

from __future__ import annotations

import argparse
import html
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

RSS_FEEDS = [
    # Рабочие ленты (проверены на ответ и валидный RSS):
    "https://www.glossy.co/feed/",
    "https://oborot.ru/feed/",
    "https://www.beautyindependent.com/feed/",
    "https://www.marketingdive.com/feeds/news/",
    "https://www.famouscampaigns.com/feed/",
    # Нерабочие ленты (отключены после проверки):
    # "https://www.cosmeticsdesign-asia.com/arc/outboundfeeds/rss/",  # HTTP 404
    # "https://www.cosmeticsdesign.com/arc/outboundfeeds/rss/",       # HTTP 404
    # "https://www.sostav.ru/rss",                                    # HTTP 200, невалидный XML (invalid token)
    # "https://adindex.ru/adindex.rss",                               # HTTP 404
    # "https://vc.ru/rss/marketing",                                  # HTTP 404
]

GEMINI_MODEL = "gemini-3.5-flash-lite"
FRESH_WINDOW_HOURS = 72
MIN_ARTICLES = 6
MIN_DISTINCT_DOMAINS = 3
MAX_PER_DOMAIN_IN_PROMPT = 5
MAX_ARTICLES = 25
REQUEST_TIMEOUT = 20
TELEGRAM_MAX_LEN = 4000
MAX_SUMMARY_CHARS = 500

USER_AGENT = (
    "Mozilla/5.0 (compatible; BeautyTrendsDigestBot/1.0; +https://github.com/)"
)

TRACKING_QUERY_PARAMS = {
    "fbclid",
    "gclid",
    "dclid",
    "yclid",
    "ymclid",
    "mc_cid",
    "mc_eid",
    "igshid",
    "igsh",
    "ref",
    "ref_src",
    "ref_url",
    "source",
    "src",
    "spm",
    "si",
    "_ga",
    "_gl",
    "_hsenc",
    "_hsmi",
    "mkt_tok",
    "vero_id",
    "vero_conv",
    "oly_anon_id",
    "oly_enc_id",
    "rb_clickid",
    "wickedid",
    "twclid",
    "ttclid",
    "msclkid",
}

URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"')]+")

SYSTEM_PROMPT = """Ты — практик маркетинга и аналитик для D2C-бренда уходовой косметики.

Твоя задача: из переданного списка новостей выбрать ровно 3 РАЗНЫХ кейса.

Правила отбора:
- Постарайся не брать больше 1 кейса с одного и того же сайта (ориентируйся на поле «Сайт»).
- Желательная комбинация:
  1) 1 кейс про бьюти / уход / K-beauty;
  2) 1 кейс про упаковку / продажи на маркетплейсах / соцсети / UGC (пользовательский контент);
  3) 1 необычная креативная механика из любой смежной ниши.
- Не выдумывай факты, даты, бренды и ссылки: опирайся только на входные данные.

Стиль и тон:
- Пиши простым живым языком, без канцелярита и воды.
- Если встречается сложный термин (white label, UGC, retention и т.п.) — коротко поясняй его в скобках.
- Никакой нумерации 1) / 2) / 3) внутри кейса.
- Без вводных фраз вроде «Вот ваш дайджест».

Формат вывода (СТРОГО Telegram HTML — используй только теги <b>...</b> и <a href="...">...</a>, без markdown-звёздочек **):
<b>Дайджест трендов и маркетинга · ДД.ММ.ГГГГ</b>

Затем ровно 3 кейса, разделённых пустой строкой. Каждый кейс:
<b>Бренд или заголовок</b> · дата · короткая суть: что сделали и почему это сработало (с понятным выводом, а не просто пересказ новости).
<b>Для уходового бренда:</b> конкретная идея адаптации (чередуй между кейсами масштабные идеи и маленькие быстрые мини-гипотезы без дорогих кампаний и съёмок).
<a href="ТОЧНАЯ_ССЫЛКА_ИЗ_ВХОДНЫХ_ДАННЫХ">Ссылка (англ.)</a>

Для подписи ссылки используй строго поле «Язык» из входных данных:
- Ссылка (англ.)
- Ссылка (рус.)
- Ссылка (кор.)"""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Article:
    title: str
    link: str
    domain: str
    language: str
    summary: str
    published: datetime | None
    source: str


def load_environment() -> None:
    """Локально подгружает .env, если файл существует; в облаке используются env-переменные."""
    env_path = Path(__file__).resolve().with_name(".env")
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)
        logger.info("Загружены переменные из локального файла .env")


def clean_url(url: str) -> str:
    """Удаляет utm_* и прочие трекинговые параметры из URL."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url

    if parts.scheme not in ("http", "https") or not parts.netloc:
        return url

    clean_params = []
    for key, value in parse_qsl(parts.query, keep_blank_values=False):
        lower_key = key.lower()
        if lower_key.startswith("utm_") or lower_key in TRACKING_QUERY_PARAMS:
            continue
        clean_params.append((key, value))

    new_query = urlencode(clean_params, doseq=True)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))


def sanitize_urls_in_text(text: str) -> str:
    """Перепроверяет и очищает все URL в финальном тексте от трекинговых параметров."""
    def _replace(match: re.Match[str]) -> str:
        raw_url = match.group(0)
        # Если в конце случайно зацепилась пунктуация — сохраняем её.
        trailing = ""
        while raw_url and raw_url[-1] in ".,;:!?)":
            trailing = raw_url[-1] + trailing
            raw_url = raw_url[:-1]
        cleaned = clean_url(html.unescape(raw_url))
        result = html.escape(cleaned, quote=True) if "&" in cleaned else cleaned
        return result + trailing

    return URL_IN_TEXT_RE.sub(_replace, text)


def get_domain(url: str) -> str:
    """Возвращает нормализованный домен без префикса www."""
    try:
        host = urlsplit(url).netloc.lower()
    except ValueError:
        return "unknown"
    return host[4:] if host.startswith("www.") else host


def detect_language(text: str) -> str:
    """Определяет язык оригинала для подписи ссылки: кор. / рус. / англ."""
    if re.search(r"[\uac00-\ud7af]", text):
        return "кор."
    if re.search(r"[а-яА-ЯёЁ]", text):
        return "рус."
    return "англ."


def clean_html(raw_text: str) -> str:
    """Удаляет HTML-теги и лишние пробелы из описания новости."""
    if not raw_text:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw_text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_SUMMARY_CHARS:
        text = text[: MAX_SUMMARY_CHARS - 1].rstrip() + "…"
    return text


def parse_entry_date(entry: feedparser.FeedParserDict) -> datetime | None:
    """Извлекает дату публикации в UTC."""
    for field in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed_struct = entry.get(field)
        if parsed_struct:
            try:
                timestamp = time.mktime(parsed_struct)
                return datetime.fromtimestamp(timestamp, tz=timezone.utc)
            except (OverflowError, TypeError, ValueError):
                continue
    return None


def fetch_feed(url: str) -> list[Article]:
    """Скачивает и парсит одну RSS-ленту. При ошибке логирует и возвращает пустой список."""
    try:
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.error("Не удалось загрузить ленту %s: %s", url, exc)
        return []

    parsed = feedparser.parse(response.content)
    if parsed.bozo and not parsed.entries:
        logger.error("Ошибка разбора RSS %s: %s", url, parsed.bozo_exception)
        return []

    source_title = (parsed.feed.get("title") or get_domain(url)).strip()
    articles: list[Article] = []

    for entry in parsed.entries:
        title = clean_html(entry.get("title", ""))
        raw_link = (entry.get("link") or "").strip()
        link = clean_url(raw_link)
        if not title or not link:
            continue

        summary_raw = entry.get("summary") or entry.get("description") or ""
        summary = clean_html(summary_raw)
        published = parse_entry_date(entry)
        domain = get_domain(link)
        language = detect_language(f"{title} {summary}")

        articles.append(
            Article(
                title=title,
                link=link,
                domain=domain,
                language=language,
                summary=summary,
                published=published,
                source=source_title,
            )
        )

    logger.info("Из ленты %s получено публикаций: %d", url, len(articles))
    return articles


def collect_articles(feed_urls: Iterable[str]) -> list[Article]:
    """Собирает свежие публикации за 72 ч с разнообразием по сайтам."""
    seen_links: set[str] = set()
    all_articles: list[Article] = []

    for url in feed_urls:
        for article in fetch_feed(url):
            if article.link in seen_links:
                continue
            seen_links.add(article.link)
            all_articles.append(article)

    if not all_articles:
        return []

    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    all_articles.sort(key=lambda a: a.published or epoch, reverse=True)

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=FRESH_WINDOW_HOURS)

    fresh = [a for a in all_articles if a.published and a.published >= cutoff]
    fresh_domains = {a.domain for a in fresh}

    selected: list[Article] = []
    domain_counts: dict[str, int] = {}
    selected_links: set[str] = set()

    def _add_article(article: Article) -> bool:
        if article.link in selected_links:
            return False
        if domain_counts.get(article.domain, 0) >= MAX_PER_DOMAIN_IN_PROMPT:
            return False
        if len(selected) >= MAX_ARTICLES:
            return False
        selected.append(article)
        selected_links.add(article.link)
        domain_counts[article.domain] = domain_counts.get(article.domain, 0) + 1
        return True

    # 1. Сначала берём свежие (<= 72 ч), ограничивая долю одного сайта.
    for article in fresh:
        _add_article(article)

    # 2. Если свежих сайтов меньше 3, добираем по 2 самые свежие новости с остальных рабочих сайтов,
    #    чтобы в одном дайджесте можно было выбрать 3 кейса с разных площадок.
    if len(fresh_domains) < MIN_DISTINCT_DOMAINS:
        for article in all_articles:
            if article.domain in fresh_domains:
                continue
            if domain_counts.get(article.domain, 0) >= 2:
                continue
            _add_article(article)

    # 3. Если всё ещё меньше MIN_ARTICLES — добираем самые последние из оставшихся.
    if len(selected) < MIN_ARTICLES:
        for article in all_articles:
            if len(selected) >= MIN_ARTICLES:
                break
            _add_article(article)

    selected_domains = sorted({a.domain for a in selected})
    logger.info(
        "Свежих (<= %d ч): %d из %d сайт(ов); в Gemini передано: %d публикаций с сайтов: %s",
        FRESH_WINDOW_HOURS,
        len(fresh),
        len(fresh_domains),
        len(selected),
        ", ".join(selected_domains),
    )
    return selected


def build_user_prompt(articles: list[Article]) -> str:
    """Формирует пользовательский промпт со списком публикаций для Gemini."""
    today = datetime.now(timezone(timedelta(hours=3))).strftime("%d.%m.%Y")
    lines = [
        f"Сегодня: {today}.",
        f"Ниже {len(articles)} публикаций из разных RSS-лент. Выбери ровно 3 лучших кейса:",
        "",
    ]

    for idx, article in enumerate(articles, start=1):
        date_str = (
            article.published.astimezone(timezone(timedelta(hours=3))).strftime("%d.%m.%Y")
            if article.published
            else "дата не указана"
        )
        lines.append(f"[{idx}] {article.title}")
        lines.append(
            f"Сайт: {article.domain} | Язык: {article.language} | Дата: {date_str}"
        )
        lines.append(f"Ссылка: {article.link}")
        if article.summary:
            lines.append(f"Кратко: {article.summary}")
        lines.append("")

    return "\n".join(lines).strip()


def generate_digest(articles: list[Article], api_key: str) -> str:
    """Генерирует текст дайджеста через google-genai и модель gemini-3.5-flash-lite."""
    client = genai.Client(api_key=api_key)
    prompt = build_user_prompt(articles)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.6,
        ),
    )

    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini вернул пустой ответ.")
    return sanitize_urls_in_text(text)


def split_message(text: str, limit: int = TELEGRAM_MAX_LEN) -> list[str]:
    """Безопасно разбивает текст на части не длиннее limit символов."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text

    while len(remaining) > limit:
        split_at = remaining.rfind("\n\n", 0, limit)
        if split_at <= 0:
            split_at = remaining.rfind("\n", 0, limit)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit

        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


def send_telegram_message(token: str, chat_id: str, text: str) -> None:
    """Отправляет дайджест в Telegram (HTML), при необходимости разбивая на части."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = split_message(text, TELEGRAM_MAX_LEN)

    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        if not response.ok and response.status_code == 400:
            logger.warning(
                "Telegram отклонил HTML-разметку (часть %d/%d), пробую отправить без parse_mode: %s",
                idx,
                len(chunks),
                response.text,
            )
            plain_payload = {
                "chat_id": chat_id,
                "text": re.sub(r"<[^>]+>", "", chunk),
                "disable_web_page_preview": True,
            }
            response = requests.post(url, json=plain_payload, timeout=REQUEST_TIMEOUT)

        if not response.ok:
            raise RuntimeError(
                f"Ошибка Telegram API (часть {idx}/{len(chunks)}): "
                f"HTTP {response.status_code} — {response.text}"
            )
        logger.info("Отправлено сообщение в Telegram (часть %d/%d)", idx, len(chunks))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ежедневный Telegram-дайджест трендов и креативного маркетинга для D2C-бренда уходовой косметики."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Вывести готовый дайджест в консоль и не отправлять в Telegram.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_environment()

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_api_key:
        logger.error("Не задана переменная окружения GEMINI_API_KEY.")
        return 1

    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not args.dry_run and (not telegram_token or not telegram_chat_id):
        logger.error(
            "Не заданы TELEGRAM_BOT_TOKEN и/или TELEGRAM_CHAT_ID. "
            "Для проверки без отправки используйте флаг --dry-run."
        )
        return 1

    articles = collect_articles(RSS_FEEDS)
    if not articles:
        logger.error("Не удалось получить ни одной публикации из RSS-лент.")
        return 1

    try:
        digest = generate_digest(articles, gemini_api_key)
    except Exception as exc:
        logger.error("Ошибка генерации дайджеста через Gemini: %s", exc)
        return 1

    if args.dry_run:
        print(digest)
        logger.info("Режим --dry-run: сообщение в Telegram не отправлялось.")
        return 0

    try:
        send_telegram_message(telegram_token, telegram_chat_id, digest)
    except Exception as exc:
        logger.error("Не удалось отправить дайджест в Telegram: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
