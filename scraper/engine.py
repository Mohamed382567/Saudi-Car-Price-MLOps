import asyncio
import random
import requests
import time
import os
from urllib.parse import urlparse
from playwright.async_api import async_playwright
from database.db_manager import insert_stage1_data, update_car_details, get_links_to_scrape
from scraper.parser import parse_car_details, extract_price_from_text
from src.preprocessing import canonical_url


async def run_phase1(pages=None):
    """Phase 1: Navigates paginated search pages and fetches canonical ad links/prices."""
    if pages is None:
        pages = int(os.getenv("SCRAPE_PAGES", "12"))
    print(f"🚀 Scraping {pages} search pages...")

    base_url = os.getenv("SCRAPE_URL")
    parsed_uri = urlparse(base_url)
    domain = f"{parsed_uri.scheme}://{parsed_uri.netloc}"

    all_data = []
    seen_links = set()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        for p_num in range(1, pages + 1):
            url = f"{base_url}&page={p_num}"
            await page.goto(url, wait_until="domcontentloaded")

            await page.evaluate("window.scrollTo(0, document.body.scrollHeight/2)")
            await asyncio.sleep(2)

            cards = await page.query_selector_all('a[id^="posts-card-body-"]')
            for card in cards:
                text = await card.inner_text()
                raw_link = await card.get_attribute("href")
                if not raw_link:
                    continue

                full_link = f"{domain}{raw_link}" if raw_link.startswith("/") else raw_link
                clean_link = canonical_url(full_link)

                if not clean_link or clean_link in seen_links:
                    continue
                seen_links.add(clean_link)

                price = extract_price_from_text(text)
                all_data.append({
                    "Full_Text": text.replace("\n", " "),
                    "Link": clean_link,
                    "Price": price,
                })
        await browser.close()

    print(f"🔗 Collected {len(all_data)} unique canonical links in Phase 1.")
    insert_stage1_data(all_data)


def run_phase2():
    """Phase 2: Fetches deep car specifications with explicit UTF-8 decoding."""
    links = get_links_to_scrape()
    print(f"🔍 Processing {len(links)} links...")
    headers = {"User-Agent": "Mozilla/5.0"}

    for url in links:
        try:
            response = requests.get(url, headers=headers, timeout=15)
            if response.status_code == 200:
                response.encoding = "utf-8"
                details = parse_car_details(response.text)
                if details:
                    update_car_details(url, details)

            time.sleep(random.uniform(0.5, 1.5))
        except Exception as e:
            print(f"⚠️ Network error on {url}: {e}")
