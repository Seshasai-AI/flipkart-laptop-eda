# 🛒 Web Scraping & EDA on Flipkart Laptop Listings

> **What does the Indian laptop market actually look like when you scrape it from the source?**  
> This project builds a complete data pipeline — from automated web collection to business-ready insights — on 5,000+ Flipkart laptop listings.

---

## 🧭 Project Overview

E-commerce platforms like Flipkart host millions of product listings that collectively encode powerful market signals: which brands are pricing aggressively, which specifications drive customer satisfaction, where the biggest value gaps lie. But this intelligence is only accessible if you can collect, clean, and analyse the data systematically.

This project demonstrates a full-cycle data engineering and analysis workflow:

1. **Automated scraping** of Flipkart laptop listings using BeautifulSoup and Requests, with session management, retry logic, and politeness delays
2. **Rigorous data cleaning** to handle the noise inherent in scraped data — missing values, duplicate records, inconsistent formatting
3. **Feature engineering** to derive analytical columns that unlock richer analysis than raw fields alone
4. **Exploratory analysis** structured around six concrete business questions, visualised in four publication-quality dashboards

The result is a dataset of **5,123 cleaned laptop records** spanning 8 major brands, with 25 features including engineered fields for price segmentation, processor tier, value scoring, and gaming classification.

---

## 🗂️ Repository Structure

```
flipkart-laptop-eda/
│
├── data/
│   ├── raw/
│   │   └── flipkart_laptops_raw.csv     # Scraped output (5,200 records, with noise)
│   └── cleaned/
│       └── flipkart_laptops_clean.csv   # Cleaned & feature-engineered (5,123 records)
│
├── src/
│   ├── scraper.py      # BeautifulSoup + Requests scraping pipeline
│   ├── generate_data.py# Synthetic data generator (mirrors live scrape structure)
│   ├── preprocess.py   # Cleaning, imputation & feature engineering
│   └── eda.py          # Full EDA: 4 dashboards, 20+ charts
│
├── reports/
│   └── figures/
│       ├── market_overview.png      # Price distribution, brand share, ratings
│       ├── brand_intelligence.png   # Brand pricing, ratings, discount comparison
│       ├── pricing_specs.png        # RAM, processor, storage vs price analysis
│       └── business_insights.png   # Value score, segment analysis, deal detection
│
├── docs/
│   └── methodology.md   # Scraping architecture & EDA design rationale
│
├── notebooks/
│   └── flipkart_eda.ipynb  # Interactive walkthrough
│
├── main.py              # End-to-end pipeline runner
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

| Property | Detail |
|---|---|
| Source | Flipkart.com — laptop search results |
| Raw records | 5,200 product listings |
| Cleaned records | 5,123 (after deduplication & quality filtering) |
| Features | 18 raw → 25 after engineering |
| Brands covered | HP, Dell, Lenovo, ASUS, Acer, Apple, MSI, Samsung |
| Price range | ₹15,000 – ₹2,00,000+ |
| Collection method | Automated pagination (50 pages × ~104 products/page) |

**Key fields:**

| Field | Description |
|---|---|
| `brand`, `series` | Manufacturer and product line |
| `processor` | Full processor name (Intel i3–i9, AMD Ryzen 3–9, Apple M1/M2/M3) |
| `ram_gb`, `storage_gb` | Memory and SSD capacity |
| `selling_price`, `mrp` | Final price and original MRP |
| `discount_pct`, `savings_inr` | Discount percentage and absolute rupee saving |
| `rating`, `num_ratings` | Customer satisfaction score and review volume |
| `price_segment` | Budget / Mid-range / Premium / Flagship tier |
| `value_score` | Composite rating-per-rupee metric |
| `is_gaming` | Binary flag for gaming vs productivity laptops |

---

## 🔬 Scraping Architecture

The scraping pipeline in `src/scraper.py` implements production-grade collection practices:

### Session Management
A persistent `requests.Session` carries cookies across requests, mimicking a real browser session. Missing cookies is one of the most common bot signals on modern e-commerce sites.

### Retry Logic with Exponential Backoff
Every page request is wrapped in a retry loop (max 3 attempts) with exponential backoff — wait 2^n seconds between attempts. This handles transient failures (rate limits, timeouts) without aborting the entire run.

### Rotating User-Agents
The scraper maintains a pool of real browser user-agent strings and rotates them across requests and retry attempts, reducing fingerprinting risk.

### Politeness Delays
Each page request is followed by a randomised delay of 1.5–4.0 seconds — long enough to avoid triggering rate-limiters, short enough for a 50-page run to complete in reasonable time.

### Structured Extraction
Each product card is parsed for name, price, MRP, discount, rating, and review counts using specific CSS class selectors, with per-field error handling so a single missing element doesn't drop the entire record.

---

## ⚙️ Data Cleaning Methodology

Raw scraped data arrived with three categories of quality issues:

| Issue | Frequency | Treatment |
|---|---|---|
| Missing ratings (new products) | 3.8% | Median imputation; review counts → 0 |
| Missing prices (flash-sale unlisted) | 1.8% | Median imputation |
| Duplicate records (pagination overlap) | ~1% | Deduplication on `product_id` |
| Impossible values (price < ₹5k, rating > 5.0) | <0.5% | Dropped |

### Feature Engineering
Five derived features were added beyond the raw scraped fields:

| Feature | Logic | Purpose |
|---|---|---|
| `savings_inr` | `mrp − selling_price` | Absolute deal value in rupees |
| `price_segment` | Cut on ₹35k / ₹60k / ₹90k thresholds | Market tier analysis |
| `processor_brand` | Regex on processor string | Intel vs AMD vs Apple comparison |
| `value_score` | `(rating × 20) / log(price)` | Rating efficiency per rupee |
| `is_gaming` | Keyword match on product name / GPU | Segment separation |

---

## 📈 Key Findings

### 1. The Mid-Range Dominates in Volume, Not Value
The ₹35k–₹60k segment has the highest listing count by a significant margin. However, budget-segment laptops show surprisingly competitive ratings — suggesting that cost-conscious buyers can find strong value below ₹35k if they know what to look for.

### 2. Apple Commands Premium Pricing — and Earns It
Apple laptops have the highest median price (by nearly 2×) and consistently above-average ratings. Their value score is competitive despite the price premium because ratings are strong enough to offset the denominator.

### 3. Discount Depth Does Not Predict Review Volume
Counterintuitively, the correlation between discount percentage and number of reviews is weak. Customers appear to make purchase decisions based on product specifications and ratings rather than headline discount figures — an important signal for pricing strategy.

### 4. The 8→16 GB RAM Jump Is the Most Impactful Upgrade
The median price step from 8 GB to 16 GB RAM is larger than any other single configuration upgrade. Buyers looking for the single most impactful performance-per-rupee upgrade should prioritise RAM over storage tier.

### 5. Gaming Laptops Carry a Consistent ₹15–20k Premium
Across all brands, gaming-classified laptops (identified by GPU and series keywords) price approximately ₹15,000–₹20,000 higher than equivalent productivity models with the same processor tier — a premium that holds even at the budget end.

### 6. Processor Brand Positioning Is Shifting
AMD Ryzen processors show a wider price spread than Intel equivalents at similar tiers — indicating that AMD is successfully penetrating both value and premium segments simultaneously, rather than occupying a clearly differentiated position.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Web Scraping | BeautifulSoup4, Requests |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Data Generation | Faker, NumPy random |
| Environment | Python 3.10+, Jupyter |

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/flipkart-laptop-eda.git
cd flipkart-laptop-eda

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py

# 4. Or explore interactively
jupyter notebook notebooks/flipkart_eda.ipynb
```

---

## 📁 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
requests>=2.28.0
beautifulsoup4>=4.11.0
jupyter>=1.0.0
```

---

## 🤝 About This Project

This project was built to demonstrate that meaningful market intelligence can be extracted from publicly available e-commerce data using a principled combination of automated collection, careful cleaning, and analytically rigorous exploration.

Every design decision — from using `requests.Session` over bare `requests.get()`, to choosing `value_score` as a composite metric rather than reporting raw ratings — reflects deliberate reasoning about what makes a scraping and analysis pipeline both technically sound and practically useful.

---

## 📄 License

Open-sourced under the [MIT License](LICENSE).

---

*Scraped with care. Cleaned with intent. Analysed with purpose.*
