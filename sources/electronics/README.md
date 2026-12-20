# Electronics evidence sources

Run a selected connector from the repository root with python -m backend.catalog followed by its source ID. Each source reads a fixed public address, caps downloads at 16 MiB, retries eligible temporary HTTP errors within a short backoff budget, and preserves the last successful batch on failure. A source status file records the most recent attempt, success, count and error. Absence of a status means the connector has never completed an attempt.

| Source | Evidence | Limits |
| --- | --- | --- |
| autoeq | Named wireless headphone models with entries in the public AutoEq measurement results index | An index entry establishes that the model appears there. It does not establish price, availability, measurements or market share. |
| uci-audio | Selected sentences from the Amazon portion of UCI Sentiment Labelled Sentences | Historical English excerpts mentioning audio accessories, without individual product or publication dates. The source selects clear sentiment. Its labels do not measure market prevalence. |
| samsung-news | Dated Samsung Global Newsroom headlines and excerpts from its Galaxy Buds RSS feed | Manufacturer statements. Coverage and recency depend on the feed. No inference of independent customer experience. |
| hn-earbuds | Public Hacker News posts returned by the Algolia search API for earbuds | English-language community discussions. Posting date differs from retrieval date. No verified ownership or country attribution. |
| amazon-india | A historical Amazon India catalog mirrored by a public research repository | Prices are undated historical INR amounts. Review fields concatenate multiple comments. Never split them on commas or treat per-product star ratings as individual sentiment labels. Network acquisition requires separate authorization. |

Each record has an ID, source locator, source URL, publisher or product URL, retrieval timestamp and SHA-256 of the original response. A missing date is intentional. The catalogue verifier re-runs the registered parser on archived bytes and compares the normalized fields. A successful check establishes source fidelity and does not independently establish truth.

## Attribution

UCI data is from Kotzias, D. (2015), Sentiment Labelled Sentences, DOI 10.24432/C57604, CC BY 4.0. This interface filters the Amazon subset by terms for headphones, headsets and earbuds. AutoEq is maintained by Jaakko Pasanen and contributors. The index credits the original measurement providers. The India catalog is distributed through thanhmaitran/amazon-product-intelligence. Public company and community sources retain their original rights and authorship.
