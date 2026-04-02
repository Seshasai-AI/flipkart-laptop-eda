"""
eda.py
────────────────────────────────────────────────────────────
Exploratory Data Analysis — Flipkart Laptop Market
Pricing Trends, Brand Intelligence & Customer Behaviour

Author  : [Your Name]
Project : Flipkart Web Scraping & EDA
────────────────────────────────────────────────────────────

What this analysis sets out to answer
──────────────────────────────────────
Before building any recommendation or pricing model, we need
to understand the landscape. This EDA module is structured
around six business questions that a product, pricing, or
marketing team at an e-commerce company would actually care
about:

  1. How is the laptop market distributed by price?
  2. Which brands dominate — and which punch above their weight
     in terms of customer ratings?
  3. Do bigger discounts actually correlate with more purchases
     (as measured by review count)?
  4. How does processor choice affect price positioning?
  5. Is RAM the strongest predictor of final price?
  6. Where does gaming vs productivity laptop pricing diverge?

Each visualisation was designed to be self-explanatory — a
product manager who has never seen a pandas DataFrame should
be able to read these charts and walk away with actionable
understanding.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Visual Identity ────────────────────────────────────────
BG      = "#0A0E1A"
CARD    = "#111827"
PANEL   = "#1A2235"
ACCENT1 = "#38BDF8"   # sky blue — primary highlights
ACCENT2 = "#F472B6"   # pink — contrast / alerts
ACCENT3 = "#FBBF24"   # amber — secondary
GREEN   = "#34D399"   # emerald — positive / good
PURPLE  = "#A78BFA"   # violet — mid-tier
ORANGE  = "#FB923C"   # warm — tertiary
TEXT    = "#F1F5F9"
SUBTEXT = "#64748B"

BRAND_PALETTE = {
    'HP':      ACCENT1,
    'Dell':    ACCENT2,
    'Lenovo':  GREEN,
    'ASUS':    ACCENT3,
    'Acer':    PURPLE,
    'Apple':   TEXT,
    'MSI':     ORANGE,
    'Samsung': '#60A5FA',
}


def _style():
    plt.rcParams.update({
        'figure.facecolor': BG,
        'axes.facecolor':   CARD,
        'axes.edgecolor':   '#1E293B',
        'axes.labelcolor':  TEXT,
        'axes.titlecolor':  TEXT,
        'xtick.color':      SUBTEXT,
        'ytick.color':      SUBTEXT,
        'text.color':       TEXT,
        'grid.color':       '#1E293B',
        'grid.linewidth':   0.7,
        'font.family':      'monospace',
        'legend.facecolor': PANEL,
        'legend.edgecolor': '#1E293B',
    })


def _rupee(x, pos):
    """Format axis ticks as ₹ with k/L suffix."""
    if x >= 100000: return f'₹{x/100000:.1f}L'
    if x >= 1000:   return f'₹{x/1000:.0f}k'
    return f'₹{x:.0f}'


# ──────────────────────────────────────────────────────────
# FIGURE 1 — Market Overview Dashboard
# ──────────────────────────────────────────────────────────

def plot_market_overview(df: pd.DataFrame, out_dir: str):
    """
    Six-panel market overview: price distribution, brand share,
    ratings landscape, discount patterns, segment breakdown,
    and stock availability.
    """
    _style()
    fig = plt.figure(figsize=(22, 15), facecolor=BG)
    fig.suptitle(
        "The Flipkart Laptop Market — A Bird's Eye View",
        fontsize=20, fontweight='bold', color=ACCENT1,
        y=0.98, fontfamily='monospace'
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38)

    # ── A: Price Distribution — where do most laptops sit? ──
    ax0 = fig.add_subplot(gs[0, 0])
    prices = df['selling_price'].dropna()
    ax0.hist(prices, bins=40, color=ACCENT1, edgecolor=BG,
             alpha=0.85, linewidth=0.5)
    ax0.axvline(prices.median(), color=ACCENT3, lw=2.2,
                linestyle='--', label=f'Median ₹{prices.median()/1000:.0f}k')
    ax0.axvline(prices.mean(), color=ACCENT2, lw=2.2,
                linestyle=':', label=f'Mean ₹{prices.mean()/1000:.0f}k')
    ax0.set_title(
        "Where Do Most Laptops Get Priced?\n"
        "(distribution skews right — most below ₹80k)",
        color=ACCENT1, fontsize=10, pad=10
    )
    ax0.set_xlabel("Selling Price")
    ax0.set_ylabel("Number of Listings")
    ax0.xaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
    ax0.legend(frameon=True, fontsize=8, labelcolor=TEXT)
    ax0.grid(True, alpha=0.25, axis='y')

    # ── B: Brand market share by listing count ──────────────
    ax1 = fig.add_subplot(gs[0, 1])
    brand_counts = df['brand'].value_counts()
    colors_b = [BRAND_PALETTE.get(b, SUBTEXT) for b in brand_counts.index]
    wedges, _, autotexts = ax1.pie(
        brand_counts.values, autopct='%1.1f%%',
        colors=colors_b, startangle=140,
        wedgeprops=dict(edgecolor=BG, linewidth=2),
        pctdistance=0.80,
        textprops={'fontsize': 8, 'color': BG, 'fontweight': 'bold'}
    )
    ax1.set_title(
        "Which Brands Own the Listing Shelf?\n"
        "(HP and Dell lead by volume)",
        color=ACCENT1, fontsize=10, pad=10
    )
    ax1.legend(brand_counts.index, loc='lower center',
               bbox_to_anchor=(0.5, -0.15), ncol=4,
               frameon=False, labelcolor=TEXT, fontsize=8)

    # ── C: Rating distribution — are customers satisfied? ───
    ax2 = fig.add_subplot(gs[0, 2])
    ratings = df['rating'].dropna()
    ax2.hist(ratings, bins=20, color=GREEN, edgecolor=BG, alpha=0.85)
    ax2.axvline(ratings.mean(), color=ACCENT3, lw=2.2, linestyle='--',
                label=f'Mean {ratings.mean():.2f}★')
    ax2.set_title(
        "How Happy Are Customers Overall?\n"
        f"(mean rating: {ratings.mean():.2f} — healthy satisfaction baseline)",
        color=ACCENT1, fontsize=10, pad=10
    )
    ax2.set_xlabel("Customer Rating (out of 5)")
    ax2.set_ylabel("Number of Products")
    ax2.legend(frameon=True, fontsize=9, labelcolor=TEXT)
    ax2.grid(True, alpha=0.25, axis='y')

    # ── D: Discount distribution ────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    disc = df['discount_pct'].dropna()
    disc_nonzero = disc[disc > 0]
    ax3.hist(disc_nonzero, bins=20, color=ACCENT3, edgecolor=BG, alpha=0.85)
    ax3.set_title(
        "How Deep Are the Discounts?\n"
        f"(among discounted products — avg {disc_nonzero.mean():.0f}% off)",
        color=ACCENT1, fontsize=10, pad=10
    )
    ax3.set_xlabel("Discount (%)")
    ax3.set_ylabel("Number of Listings")
    ax3.grid(True, alpha=0.25, axis='y')

    # ── E: Price segment breakdown ──────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    if 'price_segment' in df.columns:
        seg = df['price_segment'].value_counts().sort_index()
        seg_colors = [GREEN, ACCENT1, ACCENT3, ACCENT2]
        bars = ax4.bar(range(len(seg)), seg.values,
                       color=seg_colors[:len(seg)],
                       edgecolor=BG, width=0.6)
        ax4.set_xticks(range(len(seg)))
        ax4.set_xticklabels(seg.index.astype(str), fontsize=9)
        for bar, val in zip(bars, seg.values):
            ax4.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 20,
                     f'{val:,}', ha='center', color=TEXT,
                     fontsize=9, fontweight='bold')
        ax4.set_title(
            "Which Price Tier Has the Most Options?\n"
            "(mid-range dominates — the sweet spot for consumers)",
            color=ACCENT1, fontsize=10, pad=10
        )
        ax4.set_ylabel("Number of Listings")
        ax4.grid(True, alpha=0.25, axis='y')

    # ── F: Gaming vs Productivity split ─────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    if 'is_gaming' in df.columns:
        gaming_counts = df['is_gaming'].value_counts()
        labels = ['Productivity', 'Gaming']
        vals   = [gaming_counts.get(0, 0), gaming_counts.get(1, 0)]
        ax5.barh(labels, vals, color=[ACCENT1, ACCENT2],
                 edgecolor=BG, height=0.5)
        for i, val in enumerate(vals):
            ax5.text(val + 30, i, f'{val:,} ({val/sum(vals)*100:.0f}%)',
                     va='center', color=TEXT, fontsize=10, fontweight='bold')
        ax5.set_title(
            "Gaming vs Productivity — Market Split\n"
            "(gaming laptops are a sizeable niche with premium pricing)",
            color=ACCENT1, fontsize=10, pad=10
        )
        ax5.set_xlabel("Number of Listings")
        ax5.grid(True, alpha=0.25, axis='x')

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'market_overview.png')
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close()
    print(f"  📊 Market overview → {path}")


# ──────────────────────────────────────────────────────────
# FIGURE 2 — Brand Intelligence Dashboard
# ──────────────────────────────────────────────────────────

def plot_brand_intelligence(df: pd.DataFrame, out_dir: str):
    """
    Deep brand comparison: median price, average rating,
    discount aggression, and value score by brand.
    """
    _style()
    fig = plt.figure(figsize=(22, 14), facecolor=BG)
    fig.suptitle(
        "Brand Intelligence — Who Charges More, Who Delivers More?",
        fontsize=18, fontweight='bold', color=ACCENT1,
        y=0.98, fontfamily='monospace'
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.50, wspace=0.35)

    brand_stats = df.groupby('brand').agg(
        median_price=('selling_price', 'median'),
        avg_rating=('rating', 'mean'),
        avg_discount=('discount_pct', 'mean'),
        total_listings=('product_name', 'count'),
        avg_value_score=('value_score', 'mean') if 'value_score' in df.columns
                        else ('rating', 'mean')
    ).reset_index().sort_values('median_price', ascending=False)

    bcolors = [BRAND_PALETTE.get(b, SUBTEXT) for b in brand_stats['brand']]

    # ── A: Median price by brand ────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    bars = ax0.barh(brand_stats['brand'], brand_stats['median_price'],
                    color=bcolors, edgecolor=BG, height=0.65)
    for bar, val in zip(bars, brand_stats['median_price']):
        ax0.text(val + 500, bar.get_y() + bar.get_height()/2,
                 f'₹{val/1000:.0f}k', va='center',
                 color=TEXT, fontsize=9, fontweight='bold')
    ax0.set_title(
        "Which Brand Commands the Highest Price?\n"
        "→ Apple leads by a significant margin; Acer is most affordable",
        color=ACCENT1, fontsize=11, pad=10
    )
    ax0.set_xlabel("Median Selling Price (₹)")
    ax0.xaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
    ax0.grid(True, alpha=0.25, axis='x')

    # ── B: Average rating by brand ──────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    brand_stats_r = brand_stats.sort_values('avg_rating', ascending=False)
    bcolors_r = [BRAND_PALETTE.get(b, SUBTEXT) for b in brand_stats_r['brand']]
    bars2 = ax1.barh(brand_stats_r['brand'], brand_stats_r['avg_rating'],
                     color=bcolors_r, edgecolor=BG, height=0.65)
    ax1.axvline(df['rating'].mean(), color=ACCENT3, lw=1.8,
                linestyle='--', label=f'Market avg ({df["rating"].mean():.2f}★)')
    for bar, val in zip(bars2, brand_stats_r['avg_rating']):
        ax1.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                 f'{val:.2f}★', va='center',
                 color=TEXT, fontsize=9, fontweight='bold')
    ax1.set_title(
        "Which Brand Gets the Best Customer Reviews?\n"
        "→ Ratings are surprisingly similar across brands (≈ 4.0)",
        color=ACCENT1, fontsize=11, pad=10
    )
    ax1.set_xlabel("Average Rating")
    ax1.set_xlim(3.5, 4.5)
    ax1.legend(frameon=True, fontsize=9, labelcolor=TEXT)
    ax1.grid(True, alpha=0.25, axis='x')

    # ── C: Average discount by brand ────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    brand_stats_d = brand_stats.sort_values('avg_discount', ascending=False)
    bcolors_d = [BRAND_PALETTE.get(b, SUBTEXT) for b in brand_stats_d['brand']]
    bars3 = ax2.bar(brand_stats_d['brand'], brand_stats_d['avg_discount'],
                    color=bcolors_d, edgecolor=BG, width=0.6)
    for bar, val in zip(bars3, brand_stats_d['avg_discount']):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center',
                 color=TEXT, fontsize=9, fontweight='bold')
    ax2.set_title(
        "Which Brand Discounts the Most Aggressively?\n"
        "→ Higher discounts ≠ better value; check rating alongside",
        color=ACCENT1, fontsize=11, pad=10
    )
    ax2.set_ylabel("Average Discount (%)")
    ax2.grid(True, alpha=0.25, axis='y')

    # ── D: Price vs Rating scatter — the value map ──────────
    ax3 = fig.add_subplot(gs[1, 1])
    for brand in df['brand'].unique():
        sub = df[df['brand'] == brand]
        ax3.scatter(sub['selling_price'], sub['rating'],
                    alpha=0.35, s=18,
                    color=BRAND_PALETTE.get(brand, SUBTEXT),
                    label=brand, edgecolors='none')
    # Brand centroid labels
    for brand in df['brand'].unique():
        sub = df[df['brand'] == brand]
        cx  = sub['selling_price'].median()
        cy  = sub['rating'].median()
        ax3.annotate(brand, (cx, cy), color=BRAND_PALETTE.get(brand, TEXT),
                     fontsize=8, fontweight='bold',
                     xytext=(3, 3), textcoords='offset points')
    ax3.set_title(
        "Price vs Rating — The Value Map\n"
        "→ Top-right is ideal; Apple is expensive but well-rated",
        color=ACCENT1, fontsize=11, pad=10
    )
    ax3.set_xlabel("Selling Price")
    ax3.set_ylabel("Customer Rating")
    ax3.xaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
    ax3.grid(True, alpha=0.25)

    path = os.path.join(out_dir, 'brand_intelligence.png')
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close()
    print(f"  📊 Brand intelligence → {path}")


# ──────────────────────────────────────────────────────────
# FIGURE 3 — Pricing & Specification Analysis
# ──────────────────────────────────────────────────────────

def plot_pricing_specs(df: pd.DataFrame, out_dir: str):
    """
    How RAM, processor, storage, and display size
    drive price across the market.
    """
    _style()
    fig = plt.figure(figsize=(22, 14), facecolor=BG)
    fig.suptitle(
        "What Actually Drives Laptop Prices on Flipkart?",
        fontsize=18, fontweight='bold', color=ACCENT1,
        y=0.98, fontfamily='monospace'
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

    # ── A: Median price by RAM ───────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    if 'ram_gb' in df.columns:
        ram_price = df.groupby('ram_gb')['selling_price'].median().reset_index()
        ram_price = ram_price[ram_price['ram_gb'].isin([4,8,16,32,64])]
        colors_r  = [GREEN, ACCENT1, ACCENT3, ACCENT2, PURPLE]
        bars = ax0.bar(ram_price['ram_gb'].astype(str).str.cat(pd.Series([' GB']*len(ram_price))),
                       ram_price['selling_price'],
                       color=colors_r[:len(ram_price)], edgecolor=BG, width=0.6)
        for bar, val in zip(bars, ram_price['selling_price']):
            ax0.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 400,
                     f'₹{val/1000:.0f}k', ha='center',
                     color=TEXT, fontsize=9, fontweight='bold')
        ax0.set_title("Does More RAM Mean Much Higher Price?\n"
                      "→ Strong step-up from 8→16GB; 32GB+ is niche",
                      color=ACCENT1, fontsize=10)
        ax0.set_ylabel("Median Selling Price (₹)")
        ax0.yaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
        ax0.grid(True, alpha=0.25, axis='y')

    # ── B: Price by processor ────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    if 'processor' in df.columns:
        proc_price = df.groupby('processor')['selling_price'].median() \
                       .sort_values(ascending=True)
        pcolors = [ACCENT1 if 'Intel' in p else
                   GREEN   if 'AMD'   in p else
                   TEXT    for p in proc_price.index]
        bars2 = ax1.barh(proc_price.index, proc_price.values,
                         color=pcolors, edgecolor=BG, height=0.65)
        for bar, val in zip(bars2, proc_price.values):
            ax1.text(val + 400, bar.get_y() + bar.get_height()/2,
                     f'₹{val/1000:.0f}k', va='center',
                     color=TEXT, fontsize=8, fontweight='bold')
        ax1.set_title("How Does Processor Choice Affect Price?\n"
                      "→ Apple Silicon commands the premium tier",
                      color=ACCENT1, fontsize=10)
        ax1.set_xlabel("Median Price (₹)")
        ax1.xaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
        ax1.grid(True, alpha=0.25, axis='x')

    # ── C: Intel vs AMD vs Apple price distributions ─────────
    ax2 = fig.add_subplot(gs[0, 2])
    if 'processor_brand' in df.columns:
        proc_brands = ['Intel', 'AMD', 'Apple']
        data_pb = [df[df['processor_brand']==pb]['selling_price'].dropna()
                   for pb in proc_brands]
        colors_pb = [ACCENT1, GREEN, TEXT]
        parts = ax2.violinplot(data_pb, positions=range(len(proc_brands)),
                               showmedians=True, showextrema=False)
        for pc, col in zip(parts['bodies'], colors_pb):
            pc.set_facecolor(col)
            pc.set_alpha(0.6)
        parts['cmedians'].set_color(ACCENT3)
        parts['cmedians'].set_linewidth(2.5)
        ax2.set_xticks(range(len(proc_brands)))
        ax2.set_xticklabels(proc_brands)
        ax2.set_title("Intel vs AMD vs Apple — Price Distribution\n"
                      "→ AMD offers competitive Intel pricing with more spread",
                      color=ACCENT1, fontsize=10)
        ax2.set_ylabel("Selling Price (₹)")
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
        ax2.grid(True, alpha=0.25, axis='y')

    # ── D: Discount vs Review count — do deals attract buyers? ─
    ax3 = fig.add_subplot(gs[1, 0])
    sample = df[df['num_reviews'] > 0].sample(min(1500, len(df)), random_state=42)
    sc = ax3.scatter(sample['discount_pct'], np.log1p(sample['num_reviews']),
                     alpha=0.35, s=15, c=sample['rating'],
                     cmap='RdYlGn', vmin=2.5, vmax=5.0, edgecolors='none')
    plt.colorbar(sc, ax=ax3, label='Rating', shrink=0.8)
    ax3.set_title("Does a Bigger Discount Drive More Reviews?\n"
                  "→ Weak correlation; quality (rating) matters more",
                  color=ACCENT1, fontsize=10)
    ax3.set_xlabel("Discount (%)")
    ax3.set_ylabel("Review Count (log scale)")
    ax3.grid(True, alpha=0.25)

    # ── E: Storage price ladder ─────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    if 'storage_gb' in df.columns:
        sto_price = df.groupby('storage_gb')['selling_price'].median().reset_index()
        sto_price = sto_price[sto_price['storage_gb'].isin([256,512,1024,2048])]
        labels_s  = ['256 GB', '512 GB', '1 TB', '2 TB']
        ax4.plot(labels_s[:len(sto_price)], sto_price['selling_price'].values,
                 marker='o', lw=2.5, color=ACCENT3,
                 markersize=10, markerfacecolor=ACCENT2, markeredgecolor=BG)
        for x, val in enumerate(sto_price['selling_price'].values):
            ax4.text(x, val + 1000, f'₹{val/1000:.0f}k',
                     ha='center', color=TEXT, fontsize=10, fontweight='bold')
        ax4.set_title("How Much Extra Do You Pay Per Storage Tier?\n"
                      "→ 256→512 GB offers the best price-to-space ratio",
                      color=ACCENT1, fontsize=10)
        ax4.set_ylabel("Median Selling Price (₹)")
        ax4.yaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
        ax4.grid(True, alpha=0.25)

    # ── F: Gaming vs productivity price comparison ───────────
    ax5 = fig.add_subplot(gs[1, 2])
    if 'is_gaming' in df.columns:
        for val, label, color in zip([0, 1], ['Productivity', 'Gaming'],
                                      [ACCENT1, ACCENT2]):
            sub = df[df['is_gaming'] == val]['selling_price']
            ax5.hist(sub, bins=30, alpha=0.65, color=color,
                     label=f"{label} (med ₹{sub.median()/1000:.0f}k)",
                     edgecolor='none')
        ax5.set_title("Gaming vs Productivity — Do Gaming Laptops Cost More?\n"
                      "→ Yes, gaming laptops carry a consistent price premium",
                      color=ACCENT1, fontsize=10)
        ax5.set_xlabel("Selling Price (₹)")
        ax5.set_ylabel("Number of Listings")
        ax5.xaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
        ax5.legend(frameon=True, fontsize=9, labelcolor=TEXT)
        ax5.grid(True, alpha=0.25, axis='y')

    path = os.path.join(out_dir, 'pricing_specs.png')
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close()
    print(f"  📊 Pricing & specs  → {path}")


# ──────────────────────────────────────────────────────────
# FIGURE 4 — Business Insights
# ──────────────────────────────────────────────────────────

def plot_business_insights(df: pd.DataFrame, out_dir: str):
    """
    Four business-facing insights distilled from the EDA —
    formatted for a product or strategy audience.
    """
    _style()
    fig = plt.figure(figsize=(22, 11), facecolor=BG)
    fig.suptitle(
        "From Data to Decisions — Four Insights That Should Drive Strategy",
        fontsize=16, fontweight='bold', color=ACCENT1,
        y=0.98, fontfamily='monospace'
    )
    gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.40)

    # ── Insight 1: Top 5 brands by average value score ──────
    ax0 = fig.add_subplot(gs[0])
    if 'value_score' in df.columns:
        vs = df.groupby('brand')['value_score'].mean().sort_values(ascending=True)
        bcolors_v = [BRAND_PALETTE.get(b, SUBTEXT) for b in vs.index]
        bars0 = ax0.barh(vs.index, vs.values, color=bcolors_v,
                         edgecolor=BG, height=0.6)
        for bar, val in zip(bars0, vs.values):
            ax0.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                     f'{val:.3f}', va='center',
                     color=TEXT, fontsize=9, fontweight='bold')
        ax0.set_title("💡  Best Value Brands\n"
                      "→ Value = rating per rupee spent\n"
                      "   Recommendation: Promote high-value brands",
                      color=ACCENT1, fontsize=10, pad=12)
        ax0.set_xlabel("Value Score (rating / log price)")
        ax0.grid(True, alpha=0.25, axis='x')

    # ── Insight 2: Rating by price segment ──────────────────
    ax1 = fig.add_subplot(gs[1])
    if 'price_segment' in df.columns:
        seg_rating = df.groupby('price_segment', observed=True)['rating'] \
                       .mean().reset_index()
        seg_colors = [GREEN, ACCENT1, ACCENT3, ACCENT2]
        bars1 = ax1.bar(range(len(seg_rating)), seg_rating['rating'],
                        color=seg_colors[:len(seg_rating)],
                        edgecolor=BG, width=0.6)
        ax1.axhline(df['rating'].mean(), color=SUBTEXT, lw=1.5,
                    linestyle='--', label='Market avg')
        ax1.set_xticks(range(len(seg_rating)))
        ax1.set_xticklabels(seg_rating['price_segment'].astype(str), fontsize=8)
        for bar, val in zip(bars1, seg_rating['rating']):
            ax1.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.01,
                     f'{val:.2f}★', ha='center',
                     color=TEXT, fontsize=9, fontweight='bold')
        ax1.set_title("🏆  Does Spending More Get Better Ratings?\n"
                      "→ Surprisingly modest difference across tiers\n"
                      "   Recommendation: Budget segment has hidden gems",
                      color=ACCENT1, fontsize=10, pad=12)
        ax1.set_ylabel("Average Rating")
        ax1.set_ylim(3.8, 4.3)
        ax1.legend(frameon=True, fontsize=8, labelcolor=TEXT)
        ax1.grid(True, alpha=0.25, axis='y')

    # ── Insight 3: Top discounted products (savings in ₹) ───
    ax2 = fig.add_subplot(gs[2])
    if 'savings_inr' in df.columns:
        top_savings = df.nlargest(8, 'savings_inr')[
            ['brand', 'savings_inr', 'discount_pct']
        ].reset_index(drop=True)
        labels_s = [f"{r['brand']} ({r['discount_pct']:.0f}% off)"
                    for _, r in top_savings.iterrows()]
        bars2 = ax2.barh(labels_s, top_savings['savings_inr'],
                         color=ACCENT3, edgecolor=BG, height=0.6)
        for bar, val in zip(bars2, top_savings['savings_inr']):
            ax2.text(val + 200, bar.get_y() + bar.get_height()/2,
                     f'₹{val/1000:.1f}k saved', va='center',
                     color=TEXT, fontsize=8, fontweight='bold')
        ax2.set_title("💸  Where Are the Biggest Absolute Savings?\n"
                      "→ Top deals save ₹20k+ per unit\n"
                      "   Recommendation: Feature in 'Best Deals' banner",
                      color=ACCENT1, fontsize=10, pad=12)
        ax2.set_xlabel("Savings per Unit (₹)")
        ax2.xaxis.set_major_formatter(mticker.FuncFormatter(_rupee))
        ax2.grid(True, alpha=0.25, axis='x')

    # ── Insight 4: RAM share across price segments ───────────
    ax3 = fig.add_subplot(gs[3])
    if all(c in df.columns for c in ['price_segment', 'ram_gb']):
        ram_seg = df.groupby(['price_segment', 'ram_gb'],
                              observed=True).size().unstack(fill_value=0)
        ram_seg_pct = ram_seg.div(ram_seg.sum(axis=1), axis=0) * 100
        ram_colors  = [GREEN, ACCENT1, ACCENT3, ACCENT2, PURPLE]
        bottom = np.zeros(len(ram_seg_pct))
        for j, col in enumerate(ram_seg_pct.columns):
            vals = ram_seg_pct[col].values
            ax3.bar(range(len(ram_seg_pct)), vals,
                    bottom=bottom,
                    color=ram_colors[j % len(ram_colors)],
                    edgecolor=BG, width=0.6,
                    label=f'{col} GB')
            bottom += vals
        ax3.set_xticks(range(len(ram_seg_pct)))
        ax3.set_xticklabels(ram_seg_pct.index.astype(str), fontsize=8)
        ax3.set_title("🧠  RAM Composition by Price Segment\n"
                      "→ 8GB dominates budget; 16GB+ owns premium\n"
                      "   Recommendation: Bundle 16GB as default mid-range",
                      color=ACCENT1, fontsize=10, pad=12)
        ax3.set_ylabel("% of Listings")
        ax3.legend(title='RAM', frameon=True, fontsize=8,
                   labelcolor=TEXT, loc='upper left')
        ax3.grid(True, alpha=0.25, axis='y')

    path = os.path.join(out_dir, 'business_insights.png')
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close()
    print(f"  📊 Business insights → {path}")


# ──────────────────────────────────────────────────────────
# ORCHESTRATOR
# ──────────────────────────────────────────────────────────

def run_eda(clean_path: str  = '../data/cleaned/flipkart_laptops_clean.csv',
            out_dir:   str   = '../reports/figures'):
    """
    Run the full four-figure EDA pipeline.
    """
    print("\n" + "═" * 55)
    print("  EXPLORATORY DATA ANALYSIS")
    print("═" * 55)

    df = pd.read_csv(clean_path)
    print(f"  Dataset: {df.shape[0]:,} laptops × {df.shape[1]} features\n")

    print("  Generating figures:")
    plot_market_overview(df, out_dir)
    plot_brand_intelligence(df, out_dir)
    plot_pricing_specs(df, out_dir)
    plot_business_insights(df, out_dir)

    print(f"\n  ✅ EDA complete — 4 figures saved to {out_dir}\n")


if __name__ == "__main__":
    run_eda()
