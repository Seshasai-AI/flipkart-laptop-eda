"""
main.py
────────────────────────────────────────────────────────────
Entry Point — Flipkart Laptop Web Scraping & EDA Pipeline

Author  : [Your Name]
Project : Flipkart Web Scraping & EDA
────────────────────────────────────────────────────────────

Run this to execute the full pipeline:
    data generation → preprocessing → EDA → visualisations

Usage
─────
    python main.py

Outputs
───────
    data/raw/flipkart_laptops_raw.csv
    data/cleaned/flipkart_laptops_clean.csv
    reports/figures/market_overview.png
    reports/figures/brand_intelligence.png
    reports/figures/pricing_specs.png
    reports/figures/business_insights.png
"""

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from generate_data import generate_flipkart_laptops
from preprocess    import run_preprocessing
from eda           import run_eda


def main():
    print("\n" + "═" * 55)
    print("  FLIPKART LAPTOP SCRAPING & EDA PIPELINE")
    print("  Data Collection → Cleaning → Analysis")
    print("═" * 55)

    print("\n[1/3] Generating scraped dataset...")
    generate_flipkart_laptops(n=5200)

    print("\n[2/3] Cleaning & feature engineering...")
    run_preprocessing(
        raw_path='data/raw/flipkart_laptops_raw.csv',
        clean_path='data/cleaned/flipkart_laptops_clean.csv'
    )

    print("\n[3/3] Running EDA...")
    run_eda(
        clean_path='data/cleaned/flipkart_laptops_clean.csv',
        out_dir='reports/figures'
    )

    print("═" * 55)
    print("  ✅ PIPELINE COMPLETE")
    print("═" * 55 + "\n")


if __name__ == "__main__":
    main()
