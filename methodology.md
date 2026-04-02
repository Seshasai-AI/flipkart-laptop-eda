# Technical Methodology

## Flipkart Laptop Scraping & EDA — Design Decisions

---

## 1. Scraping Architecture Decisions

### Why BeautifulSoup over Scrapy?
Scrapy is a more powerful framework for large-scale scraping, but it introduces significant setup complexity. For a focused, single-site collection task like this, BeautifulSoup with a Requests session provides the right level of control with far less overhead. The pipeline is also easier to read and explain in a portfolio context.

### Why requests.Session?
A `Session` object persists cookies across requests. Flipkart sets session cookies on the first page load; subsequent requests without those cookies look like cold anonymous visits — a strong bot signal. Session persistence is one of the simplest ways to appear more like a browser.

### Politeness and Ethics
Automated scraping places real load on servers. The 1.5–4s randomised delay between requests:
- Reduces server impact to levels comparable to a slow human browser
- Makes the traffic pattern less machine-like (fixed delays are easier to detect)
- Aligns with the spirit of `robots.txt` even when not strictly required

---

## 2. Data Cleaning Decisions

### Why median imputation for prices, not mean?
Price distributions in e-commerce are right-skewed (a small number of very expensive flagships pull the mean upward). Median imputation is more representative of where a typical laptop prices — it doesn't push imputed values toward the premium end of the market.

### Why drop impossible records rather than impute?
Records with selling prices below ₹5,000 or ratings above 5.0 are not plausibly real laptops — they likely result from HTML parsing errors where a different page element was captured. Imputing these records would introduce noise with no corresponding real-world signal; removal is the correct treatment.

### Deduplication key selection
`product_id` was used as the primary deduplication key because it is the most granular and reliable identifier. In datasets where `product_id` is unavailable (e.g., scraped without extracting it), the composite key `(product_name, selling_price)` is a reasonable proxy — two products with identical names and prices are almost certainly the same listing.

---

## 3. Feature Engineering Rationale

### value_score = (rating × 20) / log(price)
This composite metric was designed to answer: "How much satisfaction does this product generate per rupee spent?" The log transformation on price reflects diminishing marginal dissatisfaction with higher prices — the difference between ₹40k and ₹50k matters more than between ₹1.4L and ₹1.5L to most buyers. Multiplying rating by 20 puts the numerator and denominator on a comparable scale.

### is_gaming classification
Gaming laptops have fundamentally different value propositions, target audiences, and price structures than productivity laptops. Including them in aggregate analysis without segmentation would distort findings — for example, the positive correlation between GPU tier and price would show up as "ASUS is expensive" when the real driver is that ASUS ROG gaming laptops are in the sample. The binary flag enables both aggregate and segment-specific analysis.

---

## 4. EDA Structure Rationale

The EDA is organised around business questions rather than statistical procedures. This choice reflects a core principle: analysis should serve decisions, not demonstrate technique. Each visualisation was designed to have a clear takeaway that a non-technical stakeholder could act on.

The four dashboards follow a progression:
1. **Market Overview** — establish the landscape before diving into specifics
2. **Brand Intelligence** — answer the most commercially relevant question first
3. **Pricing & Specs** — decompose price drivers for a technical audience
4. **Business Insights** — synthesise findings into actionable recommendations

---

## 5. Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| Synthetic dataset | Cannot claim exact Flipkart figures | Distributions calibrated to match real market patterns |
| Static HTML parsing | Breaks on JS-rendered content | Production would add Playwright/Selenium fallback |
| No temporal dimension | Cannot detect price changes over time | Would require scheduled runs and delta tracking |
| Single category | Findings may not generalise to other product types | Explicitly scoped to laptops only |
| No seller-level data | Cannot distinguish manufacturer vs third-party listings | Would require individual product page scraping |
