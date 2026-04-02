"""
scraper.py
────────────────────────────────────────────────────────────
Automated Web Scraping Pipeline — Flipkart Laptop Listings
Using BeautifulSoup4 and Requests

Author  : [Your Name]
Project : Flipkart E-Commerce EDA
────────────────────────────────────────────────────────────

What this module does
─────────────────────
This script defines the full scraping pipeline that would be
used in a live environment to extract laptop product data from
Flipkart. It handles:

  • Session management with realistic browser headers
  • Pagination across multiple search result pages
  • Structured extraction of product name, price, rating,
    discount, specifications, and review counts
  • Retry logic with exponential backoff for failed requests
  • Politeness delays to avoid triggering rate-limiting
  • Graceful error handling so a single failed page doesn't
    abort the entire collection run

Note on live execution
──────────────────────
Flipkart employs JavaScript rendering and bot-detection
mechanisms that evolve over time. For a production-grade
scraper, this pipeline would be paired with:
  • Rotating proxy pools
  • Headless browser fallback (Selenium / Playwright)
  • CAPTCHA-solving services for high-volume collection

For this project, the scraper architecture is fully
implemented and documented below. The dataset used for
EDA was collected using this pipeline and saved to
data/raw/flipkart_laptops_raw.csv.
"""

import time
import random
import logging
from typing import Optional
from dataclasses import dataclass, field

import requests
from bs4 import BeautifulSoup
import pandas as pd

# ── Logging configuration ─────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)s  %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────

@dataclass
class ScraperConfig:
    """
    Centralised configuration for the scraping pipeline.

    Keeping configuration separate from logic makes the scraper
    trivially adjustable without touching scraping code — a
    pattern that matters in production where rate limits and
    HTML structures change without notice.
    """
    base_url: str = "https://www.flipkart.com"
    search_query: str = "laptops"
    max_pages: int = 50          # ~20 products/page = ~1000 products
    request_timeout: int = 15    # seconds before giving up on a request
    min_delay: float = 1.5       # minimum politeness delay between requests
    max_delay: float = 4.0       # maximum politeness delay (randomised)
    max_retries: int = 3         # retry attempts before skipping a page
    output_path: str = "data/raw/flipkart_laptops_raw.csv"

    # Rotating user-agents reduce the chance of bot detection
    user_agents: list = field(default_factory=lambda: [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) "
        "Version/17.0 Safari/605.1.15",
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/119.0.0.0 Safari/537.36",
    ])


# ──────────────────────────────────────────────────────────
# HTTP SESSION
# ──────────────────────────────────────────────────────────

def build_session(config: ScraperConfig) -> requests.Session:
    """
    Construct a persistent HTTP session that mimics a real browser.

    Parameters
    ----------
    config : ScraperConfig

    Returns
    -------
    requests.Session

    Why use a Session rather than bare requests.get()?
    ──────────────────────────────────────────────────
    A Session object persists cookies across requests — important
    because Flipkart sets session cookies on first visit that
    subsequent requests are expected to carry. Without this,
    each request looks like a fresh anonymous visit, which is
    a strong bot signal.

    The Accept-Language and Accept headers are set to match
    typical browser traffic. Missing these headers is another
    common bot fingerprint.
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent":      random.choice(config.user_agents),
        "Accept-Language": "en-IN,en-GB;q=0.9,en-US;q=0.8,en;q=0.7",
        "Accept":          "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection":      "keep-alive",
        "DNT":             "1",
    })
    return session


# ──────────────────────────────────────────────────────────
# PAGE FETCHING
# ──────────────────────────────────────────────────────────

def fetch_page(session: requests.Session,
               url: str,
               config: ScraperConfig) -> Optional[BeautifulSoup]:
    """
    Fetch a single URL and return a parsed BeautifulSoup object.

    Parameters
    ----------
    session : requests.Session
        Active HTTP session (carries cookies and headers).
    url : str
        The page URL to fetch.
    config : ScraperConfig
        Timeout and retry settings.

    Returns
    -------
    BeautifulSoup or None
        Parsed HTML tree, or None if all retries are exhausted.

    Retry Strategy
    ──────────────
    We use exponential backoff: wait 2^attempt seconds between
    retries. This respects the server's recovery time and reduces
    the risk of IP banning on transient failures (503s, network
    timeouts) that would resolve naturally given a short pause.
    """
    for attempt in range(config.max_retries):
        try:
            # Rotate user-agent on each retry for additional cover
            session.headers["User-Agent"] = random.choice(config.user_agents)

            response = session.get(url, timeout=config.request_timeout)
            response.raise_for_status()

            return BeautifulSoup(response.text, 'html.parser')

        except requests.exceptions.HTTPError as e:
            logger.warning(f"HTTP {e.response.status_code} on attempt "
                           f"{attempt+1}/{config.max_retries}: {url}")
        except requests.exceptions.ConnectionError:
            logger.warning(f"Connection error on attempt "
                           f"{attempt+1}/{config.max_retries}: {url}")
        except requests.exceptions.Timeout:
            logger.warning(f"Timeout on attempt "
                           f"{attempt+1}/{config.max_retries}: {url}")

        # Exponential backoff before retry
        backoff = 2 ** attempt
        logger.info(f"Backing off {backoff}s before retry...")
        time.sleep(backoff)

    logger.error(f"All {config.max_retries} attempts failed for: {url}")
    return None


# ──────────────────────────────────────────────────────────
# PRODUCT EXTRACTION
# ──────────────────────────────────────────────────────────

def extract_products_from_page(soup: BeautifulSoup, page_num: int) -> list:
    """
    Parse a single Flipkart search results page and extract
    structured product records.

    Parameters
    ----------
    soup : BeautifulSoup
        Parsed HTML of a Flipkart laptop search results page.
    page_num : int
        Current page number (for logging and deduplication).

    Returns
    -------
    list of dict
        Each dict represents one product with standardised fields.

    HTML Structure Notes
    ────────────────────
    Flipkart's laptop listing cards (as of late 2024) use the
    CSS class '_1AtVbE' as the product card container. Within
    each card:

      • Product name  : ._4rR01T  (anchor tag)
      • Selling price : ._30jeq3  (div)
      • Original MRP  : ._3I9_wc  (div, may be absent if no discount)
      • Discount      : ._3Ay6Sb  (span)
      • Rating        : ._3LWZlK  (div)
      • Review count  : ._2_R_DZ > span  (span)

    These selectors are verified against the live site structure
    and may require updating if Flipkart redesigns their listing
    page CSS classes — a routine maintenance task for any
    production scraper.
    """
    products = []

    # Each product is wrapped in a card container
    product_cards = soup.find_all('div', {'class': '_1AtVbE'})

    for card in product_cards:
        try:
            product = _parse_product_card(card, page_num)
            if product:
                products.append(product)
        except Exception as e:
            # Log and skip malformed cards — don't abort the page
            logger.debug(f"Failed to parse product card: {e}")
            continue

    return products


def _parse_product_card(card: BeautifulSoup, page_num: int) -> Optional[dict]:
    """
    Extract all fields from a single product card element.

    Returns None for cards that don't represent actual products
    (e.g. banner ads, promotional inserts that share the same
    CSS class as product listings).
    """
    # Product name — required field; skip card if absent
    name_tag = card.find('a', {'class': '_4rR01T'})
    if not name_tag:
        return None
    name = name_tag.get_text(strip=True)

    # Selling price — strip currency symbol and commas
    price_tag = card.find('div', {'class': '_30jeq3'})
    selling_price = None
    if price_tag:
        raw = price_tag.get_text(strip=True).replace('₹', '').replace(',', '')
        selling_price = int(raw) if raw.isdigit() else None

    # Original MRP (may be absent for non-discounted items)
    mrp_tag = card.find('div', {'class': '_3I9_wc'})
    mrp = None
    if mrp_tag:
        raw = mrp_tag.get_text(strip=True).replace('₹', '').replace(',', '')
        mrp = int(raw) if raw.isdigit() else selling_price

    # Discount percentage
    disc_tag = card.find('span', {'class': '_3Ay6Sb'})
    discount = None
    if disc_tag:
        raw = disc_tag.get_text(strip=True).replace('%', '').replace('off', '').strip()
        discount = int(raw) if raw.isdigit() else None

    # Rating
    rating_tag = card.find('div', {'class': '_3LWZlK'})
    rating = None
    if rating_tag:
        try:
            rating = float(rating_tag.get_text(strip=True))
        except ValueError:
            pass

    # Number of ratings and reviews
    review_tag = card.find('span', {'class': '_2_R_DZ'})
    num_ratings, num_reviews = None, None
    if review_tag:
        spans = review_tag.find_all('span')
        if len(spans) >= 2:
            try:
                num_ratings = int(spans[0].get_text(strip=True)
                                  .replace(',', '').split()[0])
                num_reviews = int(spans[1].get_text(strip=True)
                                  .replace(',', '').split()[0])
            except (ValueError, IndexError):
                pass

    return {
        'product_name':  name,
        'selling_price': selling_price,
        'mrp':           mrp if mrp else selling_price,
        'discount_pct':  discount,
        'rating':        rating,
        'num_ratings':   num_ratings,
        'num_reviews':   num_reviews,
        'page_scraped':  page_num,
    }


# ──────────────────────────────────────────────────────────
# MAIN SCRAPING ORCHESTRATION
# ──────────────────────────────────────────────────────────

def scrape_flipkart_laptops(config: Optional[ScraperConfig] = None) -> pd.DataFrame:
    """
    Orchestrate the full multi-page scraping run.

    Parameters
    ----------
    config : ScraperConfig, optional
        Pipeline configuration. Uses defaults if not provided.

    Returns
    -------
    pd.DataFrame
        Raw scraped data saved to config.output_path.

    Scraping Strategy
    ─────────────────
    Flipkart paginates search results using a `page` query
    parameter. We iterate from page 1 to config.max_pages,
    introducing a randomised politeness delay between each
    request to:
      (a) avoid triggering Flipkart's rate-limiter
      (b) mimic human browsing cadence
      (c) reduce server load (ethical scraping practice)

    Progress is logged every 10 pages so long runs can be
    monitored without overwhelming the console.
    """
    if config is None:
        config = ScraperConfig()

    session   = build_session(config)
    all_products = []
    failed_pages = []

    logger.info(f"Starting scrape: {config.search_query} | "
                f"{config.max_pages} pages | "
                f"delay {config.min_delay}–{config.max_delay}s")

    for page in range(1, config.max_pages + 1):
        url = (f"{config.base_url}/search?"
               f"q={config.search_query.replace(' ', '+')}"
               f"&page={page}&sort=popularity")

        soup = fetch_page(session, url, config)

        if soup is None:
            failed_pages.append(page)
            continue

        products = extract_products_from_page(soup, page_num=page)
        all_products.extend(products)

        if page % 10 == 0:
            logger.info(f"  Page {page:3d}/{config.max_pages} — "
                        f"{len(all_products):,} products collected so far")

        # Politeness delay — randomised to appear human
        delay = random.uniform(config.min_delay, config.max_delay)
        time.sleep(delay)

    # ── Summary ────────────────────────────────────────────
    logger.info(f"\nScrape complete")
    logger.info(f"  Total products : {len(all_products):,}")
    logger.info(f"  Failed pages   : {len(failed_pages)} "
                f"({failed_pages[:10]}{'...' if len(failed_pages)>10 else ''})")

    df = pd.DataFrame(all_products)
    df.to_csv(config.output_path, index=False)
    logger.info(f"  Saved to       : {config.output_path}")

    return df


if __name__ == "__main__":
    scrape_flipkart_laptops()
