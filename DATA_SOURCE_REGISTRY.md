# Data Source Registry

## Competitive Intelligence Connectors (`backend/catalog.py`)
1. `autoeq` — `https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/results/INDEX.md` — `229` wireless headphone models (OK, SHA-256 archived). Establishes indexed model names only.
2. `amazon-india` — `https://raw.githubusercontent.com/thanhmaitran/amazon-product-intelligence/main/data/raw/amazon.csv` — `170` records (`85` products + `85` review bundles, OK, SHA-256 archived). Undated historical INR prices (`historical=True`).
3. `uci-audio` — `https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip` — `74` audio review excerpts (OK, SHA-256 archived). Historical English sentiment excerpts (CC BY 4.0).
4. `samsung-news` — `https://news.samsung.com/global/tag/galaxy-buds/feed` — `18` official dated Galaxy Buds announcements (OK, SHA-256 archived).
5. `apple-news` — `https://www.apple.com/newsroom/rss-feed.rss` — `20` dated Apple Newsroom RSS items (OK, SHA-256 archived).
6. `soundguys-news` — `https://www.soundguys.com/feed/` — `10` dated SoundGuys audio news/review items (OK, SHA-256 archived).
7. `hn-earbuds` — `https://hn.algolia.com/api/v1/search_by_date?query=earbuds&tags=story&hitsPerPage=60` — `56` dated Hacker News stories (OK, SHA-256 archived).
8. `hn-comments` — `https://hn.algolia.com/api/v1/search_by_date?query=earbuds&tags=comment&hitsPerPage=60` — `57` dated Hacker News user comments (OK, SHA-256 archived).
9. `github-audio` — `https://api.github.com/search/repositories?q=earbuds+OR+%22bluetooth+audio%22+OR+%22noise+cancellation%22&sort=updated&per_page=30` — `30` public repositories (OK, SHA-256 archived).
10. `gdelt-audio` — `https://api.gdeltproject.org/api/v2/doc/doc?query=earbuds%20sourcelang:eng&mode=ArtList&maxrecords=30&format=json` — Currently failing (`HTTP 400` / upstream timeout); restriction and status surfaced in Data Source Management.

## Preserved Optional Commodity Benchmark (`backend/research.py`)
- Brent (`9,147` observations) and WTI (`9,561` observations) daily spot series from `datasets/oil-prices` remain preserved for the optional `/oil` / `/research` demonstration.
