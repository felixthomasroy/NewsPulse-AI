import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("NEWSDATA_API_KEY")

API_URL = "https://newsdata.io/api/1/latest"


def fetch_news(
    country="in",
    category="",
    keyword="",
    pages=1
):

    if not API_KEY:
        raise ValueError("API key missing in .env file")

    params = {
        "apikey": API_KEY,
        "language": "en"
    }

    if country:
        params["country"] = country

    if category:
        params["category"] = category

    if keyword.strip():
        params["q"] = keyword.strip()

    articles = []
    seen = set()

    for _ in range(pages):

        try:
            response = requests.get(
                API_URL,
                params=params,
                timeout=30
            )

        except requests.RequestException:
            raise RuntimeError(
                "Unable to connect to NewsData.io"
            ) from None

        if response.status_code == 429:
            raise RuntimeError(
                "API rate limit reached"
            )

        try:
            data = response.json()

        except ValueError:
            raise RuntimeError(
                "Invalid API response"
            ) from None

        if data.get("status") != "success":

            error = data.get("results", {})

            if isinstance(error, dict):
                message = error.get(
                    "message",
                    "Check API key and plan limits"
                )
            else:
                message = "Check API key and plan limits"

            raise RuntimeError(
                str(message).replace(API_KEY, "[REDACTED]")
            )

        for article in data.get("results", []):

            title = article.get("title") or ""

            if not title.strip():
                continue

            identifier = (
                article.get("article_id")
                or article.get("link")
                or title.lower().strip()
            )

            if identifier in seen:
                continue

            seen.add(identifier)

            articles.append({
                "headline": title,
                "description": article.get("description") or "",
                "source": article.get("source_id") or "Unknown",
                "date": article.get("pubDate") or "",
                "url": article.get("link") or "",
                "image": article.get("image_url") or ""
            })

        next_page = data.get("nextPage")

        if not next_page:
            break

        params["page"] = next_page

    return articles


if __name__ == "__main__":

    try:

        articles = fetch_news()

        print("API connected successfully!")
        print("Articles received:", len(articles))

        for article in articles:

            print("\nHeadline:", article["headline"])
            print("Source:", article["source"])

    except Exception as e:
        print("Error:", e)