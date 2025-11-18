import requests
from bs4 import BeautifulSoup
import json
from urllib.parse import urljoin, urlparse

def scrape_page(url, depth=0, max_depth=0, visited=None):
    """Recursively scrape text from a page and (optionally) its child links."""
    if visited is None:
        visited = set()

    if url in visited or depth > max_depth:
        return []

    print(f"🔗 Scraping: {url}")
    visited.add(url)

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
    except Exception as e:
        print(f"❌ Error fetching {url}: {e}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")

    # Extract visible text
    paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
    text = "\n".join(paragraphs)

    results = [{"url": url, "content": text}]

    # Optionally follow links (depth 1 or 2)
    if depth < max_depth:
        base = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        for link in soup.find_all("a", href=True):
            href = link["href"]
            full_url = urljoin(base, href)
            if full_url.startswith(base):  # stay within same domain
                results.extend(scrape_page(full_url, depth + 1, max_depth, visited))

    return results


if __name__ == "__main__":
    url = input("Enter webpage URL: ").strip()
    try:
        depth = int(input("Enter crawl depth (0 for main page only): ").strip())
    except ValueError:
        depth = 0

    pages = scrape_page(url, depth=0, max_depth=depth)

    # Combine all text into a single document
    combined_content = "\n".join([p["content"] for p in pages])

    data = {
        "url": url,
        "depth": depth,
        "pages_scraped": len(pages),
        "content": combined_content,
    }

    with open("page_data.json", "w") as f:
        json.dump(data, f, indent=2)

    print(f"\n✅ Scraped {len(pages)} pages (depth={depth})")
    print(f"🗂️  Saved to page_data.json")
