"""
preprocess.py
────────────────────────────────────────────────────────────
Data Cleaning & Preprocessing Pipeline
Flipkart Laptop E-Commerce Dataset

Author  : [Your Name]
Project : Flipkart Web Scraping & EDA
────────────────────────────────────────────────────────────

On the philosophy of cleaning scraped data
───────────────────────────────────────────
Scraped data is inherently messier than curated datasets.
It arrives with null values where a product page didn't render
fully, duplicate rows from overlapping pagination, price fields
that contain currency symbols and commas, and specification
strings that need to be parsed into typed columns.

This module handles all of that — methodically, with a full
audit trail of every change made. The goal is a cleaned dataset
that is:
  (a) Free of duplicates and structurally consistent
  (b) Typed correctly — prices as integers, ratings as floats
  (c) Enriched with derived columns that unlock deeper analysis
  (d) Documented well enough that any analyst could reproduce
      the cleaning decisions independently
"""

import pandas as pd
import numpy as np
import re
import os

# ──────────────────────────────────────────────────────────
# STEP 1 — Load & Audit the Raw Data
# ──────────────────────────────────────────────────────────

def load_and_audit(filepath: str) -> pd.DataFrame:
    """
    Load the raw scraped dataset and print a data quality audit.

    Parameters
    ----------
    filepath : str
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Unmodified raw data.

    The audit report here serves two purposes:
    1. Immediate visibility into data quality issues before cleaning
    2. A reference baseline to compare against after cleaning —
       so we can quantify exactly how much was fixed and whether
       our cleaning decisions affected record counts materially.
    """
    df = pd.read_csv(filepath)

    print("═" * 55)
    print("  RAW DATA AUDIT")
    print("═" * 55)
    print(f"  Shape         : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Duplicate rows: {df.duplicated().sum()}")
    print(f"\n  Missing values per column:")
    for col in df.columns:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            pct = null_count / len(df) * 100
            print(f"    {col:<22}: {null_count:>4} ({pct:.1f}%)")
    print()
    return df


# ──────────────────────────────────────────────────────────
# STEP 2 — Remove Duplicates
# ──────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify and remove duplicate product records.

    Duplicates in scraped data arise primarily from:
    - Pagination overlap: the scraper fetches the last item of
      page N and the first item of page N+1 simultaneously
    - Re-listed products: sellers occasionally list the same
      laptop under marginally different product IDs

    We deduplicate on product_id as the primary key. If product_id
    is absent (e.g. in live-scraped data), we fall back to
    (product_name, selling_price) as a composite key.
    """
    before = len(df)

    if 'product_id' in df.columns:
        df = df.drop_duplicates(subset='product_id', keep='first')
    else:
        df = df.drop_duplicates(subset=['product_name', 'selling_price'], keep='first')

    removed = before - len(df)
    print(f"  ✓ Duplicates removed : {removed} records "
          f"({removed/before*100:.1f}% of raw data)")
    return df.reset_index(drop=True)


# ──────────────────────────────────────────────────────────
# STEP 3 — Handle Missing Values
# ──────────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute or remove missing values with context-appropriate strategies.

    Strategy rationale
    ──────────────────
    Different columns warrant different imputation strategies:

    selling_price (missing ~2%)
        These rows represent flash-sale items that were temporarily
        unlisted at scrape time. Imputing with column median preserves
        the record for analysis without introducing extreme values
        that a mean imputation might.

    rating / num_ratings / num_reviews (missing ~4%)
        Missing here means the product has no ratings yet —
        typically a newly listed item. We impute rating with the
        column median (a conservative estimate) and counts with 0,
        since zero reviews is factually accurate for new listings.

    discount_pct (missing ~2%)
        Missing discount usually means the product is listed at
        full MRP. Imputing with 0 is semantically correct.
    """
    # Price imputation
    if 'selling_price' in df.columns:
        median_price = df['selling_price'].median()
        n_imputed    = df['selling_price'].isnull().sum()
        df['selling_price'] = df['selling_price'].fillna(median_price)
        print(f"  ✓ selling_price  : {n_imputed} nulls → median (₹{median_price:,.0f})")

    # Rating imputation
    if 'rating' in df.columns:
        median_rating = df['rating'].median()
        n_imputed     = df['rating'].isnull().sum()
        df['rating']  = df['rating'].fillna(median_rating)
        print(f"  ✓ rating         : {n_imputed} nulls → median ({median_rating})")

    # Review counts — zero is semantically accurate for new products
    for col in ['num_ratings', 'num_reviews']:
        if col in df.columns:
            n = df[col].isnull().sum()
            df[col] = df[col].fillna(0).astype(int)
            print(f"  ✓ {col:<16}: {n} nulls → 0 (new products)")

    # Discount — missing means no discount applied
    if 'discount_pct' in df.columns:
        n = df['discount_pct'].isnull().sum()
        df['discount_pct'] = df['discount_pct'].fillna(0)
        print(f"  ✓ discount_pct   : {n} nulls → 0 (no discount)")

    return df


# ──────────────────────────────────────────────────────────
# STEP 4 — Type Coercion & Sanity Checks
# ──────────────────────────────────────────────────────────

def enforce_types_and_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce correct dtypes and remove physically impossible values.

    Impossible values can enter the dataset through:
    - HTML parsing errors (a stray character in a price field)
    - Seller data entry mistakes (rating of 6.0, negative price)
    - Currency conversion artefacts in international listings

    We treat these as data quality failures and remove them
    rather than attempting imputation, since the records are
    not trustworthy even if individual fields look reasonable.
    """
    before = len(df)

    # Enforce numeric types
    numeric_cols = ['mrp', 'selling_price', 'discount_pct',
                    'rating', 'num_ratings', 'num_reviews',
                    'ram_gb', 'storage_gb', 'display_size']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove physically impossible records
    if 'selling_price' in df.columns:
        df = df[df['selling_price'] > 5000]   # sub-₹5k laptops are not real
    if 'selling_price' in df.columns and 'mrp' in df.columns:
        df = df[df['selling_price'] <= df['mrp'] * 1.05]  # price ≤ MRP + 5% tolerance
    if 'rating' in df.columns:
        df = df[df['rating'].between(1.0, 5.0)]
    if 'discount_pct' in df.columns:
        df = df[df['discount_pct'].between(0, 80)]  # >80% laptop discount is implausible

    removed = before - len(df)
    print(f"  ✓ Impossible records removed: {removed}")
    return df.reset_index(drop=True)


# ──────────────────────────────────────────────────────────
# STEP 5 — Feature Engineering
# ──────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive analytical features from cleaned raw columns.

    These features are not directly scraped — they are computed
    from combinations of existing fields to enable richer analysis
    and more informative visualisations.

    Feature Descriptions
    ────────────────────
    savings_inr
        The absolute rupee saving per unit. More intuitive than
        discount_pct for communicating value to consumers and
        for identifying high-value deals in absolute terms.

    price_segment
        Categorical segmentation of laptops into Budget / Mid-range /
        Premium / Flagship tiers based on selling price thresholds
        calibrated to the Indian market (2024 pricing).

    processor_brand
        Intel vs AMD vs Apple — extracted from the processor string.
        Enables brand-level performance and pricing comparisons
        without parsing the full processor name.

    processor_tier
        Maps processors to a 1–4 performance tier. Allows analysis
        of price vs performance positioning across brands.

    value_score
        A composite metric: (rating × 20) / log(price).
        Higher values indicate better subjective value — a product
        that earns strong ratings relative to its price point.
        The log transformation dampens the effect of large price
        differences on the denominator.

    is_gaming
        Binary flag derived from series name / GPU. Gaming laptops
        have a distinct price-performance profile and warrant
        separate analysis from productivity machines.
    """
    # Savings in absolute rupees
    if 'mrp' in df.columns and 'selling_price' in df.columns:
        df['savings_inr'] = (df['mrp'] - df['selling_price']).clip(lower=0).astype(int)

    # Price segmentation — Indian market calibrated thresholds
    if 'selling_price' in df.columns:
        df['price_segment'] = pd.cut(
            df['selling_price'],
            bins=[0, 35000, 60000, 90000, float('inf')],
            labels=['Budget\n(< ₹35k)', 'Mid-Range\n(₹35–60k)',
                    'Premium\n(₹60–90k)', 'Flagship\n(> ₹90k)']
        )

    # Processor brand extraction
    if 'processor' in df.columns:
        def _proc_brand(p):
            p = str(p).lower()
            if 'intel' in p: return 'Intel'
            if 'amd'   in p: return 'AMD'
            if 'apple' in p: return 'Apple'
            return 'Other'

        def _proc_tier(p):
            p = str(p).lower()
            if any(x in p for x in ['i9', 'ryzen 9', 'm3', 'm2 pro', 'm3 pro']): return 4
            if any(x in p for x in ['i7', 'ryzen 7', 'm2', 'm1 pro']): return 3
            if any(x in p for x in ['i5', 'ryzen 5', 'm1']): return 2
            return 1

        df['processor_brand'] = df['processor'].apply(_proc_brand)
        df['processor_tier']  = df['processor'].apply(_proc_tier)

    # Value score — rating efficiency per rupee (log-scaled)
    if 'rating' in df.columns and 'selling_price' in df.columns:
        df['value_score'] = (
            (df['rating'] * 20) / np.log(df['selling_price'].clip(lower=1))
        ).round(3)

    # Gaming flag
    gaming_keywords = ['gaming', 'rog', 'tuf', 'nitro', 'predator',
                       'legion', 'g15', 'victus', 'omen', 'msi', 'raider',
                       'katana', 'rtx', 'gtx']
    if 'product_name' in df.columns:
        name_lower = df['product_name'].str.lower()
        df['is_gaming'] = name_lower.apply(
            lambda x: int(any(kw in x for kw in gaming_keywords))
        )

    # RAM category
    if 'ram_gb' in df.columns:
        df['ram_category'] = pd.cut(
            df['ram_gb'],
            bins=[0, 8, 16, 32, 128],
            labels=['≤8 GB', '16 GB', '32 GB', '64+ GB']
        )

    n_features = sum([
        'savings_inr' in df.columns,
        'price_segment' in df.columns,
        'processor_brand' in df.columns,
        'value_score' in df.columns,
        'is_gaming' in df.columns,
    ])
    print(f"  ✓ {n_features} engineered features added")
    return df


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────

def run_preprocessing(
        raw_path: str    = '../data/raw/flipkart_laptops_raw.csv',
        clean_path: str  = '../data/cleaned/flipkart_laptops_clean.csv'
) -> pd.DataFrame:
    """
    Execute the full cleaning pipeline and save the result.

    Returns
    -------
    pd.DataFrame
        Cleaned, feature-enriched dataset.
    """
    print("\n" + "═" * 55)
    print("  PREPROCESSING PIPELINE")
    print("═" * 55)

    df = load_and_audit(raw_path)

    print("\n  Cleaning steps:")
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = enforce_types_and_bounds(df)

    print("\n  Feature engineering:")
    df = engineer_features(df)

    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    df.to_csv(clean_path, index=False)

    print(f"\n  ✅ Cleaned dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"     Saved → {clean_path}\n")
    return df


if __name__ == "__main__":
    run_preprocessing(
        raw_path='../data/raw/flipkart_laptops_raw.csv',
        clean_path='../data/cleaned/flipkart_laptops_clean.csv'
    )
