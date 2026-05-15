"""
Module 3: Stock Similarity Analysis Using Normalized Euclidean Distance
========================================================================
Motivating Question: Using historical stock data, can we accurately group
similar stocks together to help portfolio managers identify stocks that
match their risk tolerance and return objectives?

API: Alpha Vantage (https://www.alphavantage.co/)
"""

import os
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import squareform
import warnings
warnings.filterwarnings("ignore")

# Save outputs next to the script, works on Windows, Mac, and Linux
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
CHART_PATH = os.path.join(OUTPUT_DIR, "stock_analysis_charts.png")

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
API_KEY = "YOUR_ALPHA_VANTAGE_API_KEY"   # <-- replace with your key
# Free demo key for testing (limited to a few symbols):
# API_KEY = "demo"

# Stocks chosen across 5 sectors to test whether clustering
# can recover known sector groupings without being told them.
STOCKS = {
    "AAPL":  "Technology",
    "MSFT":  "Technology",
    "NVDA":  "Technology",
    "GOOGL": "Technology",
    "JPM":   "Finance",
    "BAC":   "Finance",
    "GS":    "Finance",
    "WFC":   "Finance",
    "JNJ":   "Healthcare",
    "PFE":   "Healthcare",
    "MRK":   "Healthcare",
    "ABT":   "Healthcare",
    "XOM":   "Energy",
    "CVX":   "Energy",
    "COP":   "Energy",
    "WMT":   "Consumer",
    "TGT":   "Consumer",
    "AMZN":  "Consumer",
}

SECTOR_COLORS = {
    "Technology": "#4C9BE8",
    "Finance":    "#E8834C",
    "Healthcare": "#6BBF5E",
    "Energy":     "#C65E5E",
    "Consumer":   "#9B59B6",
}

# ─────────────────────────────────────────────────────────────
# STEP 1 — DATA COLLECTION
# ─────────────────────────────────────────────────────────────

def fetch_monthly_data(symbol: str, api_key: str) -> pd.DataFrame | None:
    """
    Fetch monthly adjusted close prices from Alpha Vantage.
    Returns a DataFrame indexed by date with columns [close].

    Common bug: Alpha Vantage free tier throttles to 5 requests/min.
    Add time.sleep(13) between calls if you hit rate limits (429 errors).
    """
    url = (
        "https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_MONTHLY_ADJUSTED"
        f"&symbol={symbol}"
        f"&apikey={api_key}"
    )
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        # Bug trap: API returns {"Information": "..."} when rate limited
        if "Monthly Adjusted Time Series" not in data:
            print(f"  [!] {symbol}: unexpected response — {list(data.keys())}")
            return None

        ts = data["Monthly Adjusted Time Series"]
        df = pd.DataFrame.from_dict(ts, orient="index")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        # Use adjusted close to account for splits/dividends
        df = df[["5. adjusted close"]].rename(columns={"5. adjusted close": "close"})
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        return df

    except requests.exceptions.RequestException as e:
        print(f"  [!] Network error for {symbol}: {e}")
        return None


def load_all_stocks(stocks: dict, api_key: str) -> dict[str, pd.DataFrame]:
    """Fetch data for every symbol; skip failures gracefully."""
    import time
    raw = {}
    for i, symbol in enumerate(stocks):
        print(f"  Fetching {symbol} ({i+1}/{len(stocks)}) …")
        df = fetch_monthly_data(symbol, api_key)
        if df is not None and not df.empty:
            raw[symbol] = df
        time.sleep(13)          # stay inside free-tier rate limit
    return raw


# ─────────────────────────────────────────────────────────────
# STEP 2 — DATA CLEANING & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

def clean_and_align(raw: dict[str, pd.DataFrame],
                    lookback_years: int = 5) -> pd.DataFrame:
    """
    Align all series to a common date range, forward-fill gaps, and
    restrict to the most recent `lookback_years` years of data.

    Common bugs:
      • Different symbols have different history lengths → align on the
        intersection of dates to avoid NaN-heavy columns.
      • Non-trading months (e.g. stock was delisted then relisted) leave
        isolated NaN rows; forward-fill handles these.
      • Numeric conversion: Alpha Vantage returns strings — always cast
        to float before arithmetic.
    """
    combined = pd.concat(
        {sym: df["close"] for sym, df in raw.items()}, axis=1
    )
    combined.columns.name = None

    # Restrict to recent history
    cutoff = combined.index.max() - pd.DateOffset(years=lookback_years)
    combined = combined[combined.index >= cutoff]

    # Forward-fill then backward-fill isolated gaps (≤ 2 months)
    combined = combined.ffill(limit=2).bfill(limit=2)

    # Drop any column still >5 % NaN after filling
    thresh = int(len(combined) * 0.95)
    combined = combined.dropna(axis=1, thresh=thresh)

    # Drop remaining NaN rows (edge effects at the start of history)
    combined = combined.dropna()

    print(f"\n  Cleaned price matrix: {combined.shape[0]} months × "
          f"{combined.shape[1]} stocks")
    return combined


def engineer_features(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive per-stock summary statistics used as feature vectors:

      • annualised_return   — compound annual growth rate (CAGR)
      • annualised_vol      — standard deviation of monthly returns × √12
      • sharpe_proxy        — return / vol (no risk-free rate, for ranking)
      • max_drawdown        — worst peak-to-trough decline
      • ma3_slope           — slope of the 3-month moving average (momentum)
      • ma12_slope          — slope of the 12-month moving average (trend)
      • skewness            — asymmetry of return distribution
    """
    monthly_returns = price_df.pct_change().dropna()
    n_months = len(monthly_returns)

    features = {}
    for sym in price_df.columns:
        prices = price_df[sym]
        ret    = monthly_returns[sym]
        n      = n_months

        # CAGR
        cagr = (prices.iloc[-1] / prices.iloc[0]) ** (12 / n) - 1

        # Annualised volatility
        vol = ret.std() * np.sqrt(12)

        # Sharpe proxy
        sharpe = cagr / vol if vol != 0 else 0

        # Maximum drawdown
        roll_max   = prices.cummax()
        drawdown   = (prices - roll_max) / roll_max
        max_dd     = drawdown.min()

        # Moving average slopes (normalised by current price)
        ma3  = prices.rolling(3).mean()
        ma12 = prices.rolling(12).mean()
        # slope = rise over the window / current price → dimensionless
        ma3_slope  = (ma3.iloc[-1]  - ma3.iloc[-4])  / prices.iloc[-1]  if len(prices) > 4  else 0
        ma12_slope = (ma12.iloc[-1] - ma12.iloc[-13]) / prices.iloc[-1] if len(prices) > 13 else 0

        # Return skewness
        skew = float(ret.skew())

        features[sym] = {
            "annualised_return": cagr,
            "annualised_vol":    vol,
            "sharpe_proxy":      sharpe,
            "max_drawdown":      max_dd,
            "ma3_slope":         ma3_slope,
            "ma12_slope":        ma12_slope,
            "skewness":          skew,
        }

    feat_df = pd.DataFrame(features).T
    print(f"\n  Feature matrix shape: {feat_df.shape}")
    return feat_df


# ─────────────────────────────────────────────────────────────
# STEP 3 — NORMALISED EUCLIDEAN DISTANCE
# ─────────────────────────────────────────────────────────────

def min_max_normalise(feat_df: pd.DataFrame) -> pd.DataFrame:
    """
    Min-max scale every feature to [0, 1].

    Why normalise before Euclidean distance?
    Without normalisation, features with large numeric ranges (e.g.
    annualised_return in percent) dominate the distance calculation and
    drown out features with small ranges (e.g. skewness ≈ 0–1).
    After min-max scaling all features contribute equally.

    Bug to watch for: if a feature has zero variance (all stocks have the
    same value), the denominator is 0. We clip those columns to 0.
    """
    norm = feat_df.copy()
    for col in norm.columns:
        col_min = norm[col].min()
        col_max = norm[col].max()
        rng = col_max - col_min
        if rng == 0:
            norm[col] = 0.0          # all identical → no discriminating power
        else:
            norm[col] = (norm[col] - col_min) / rng
    return norm


def normalised_euclidean_distance(norm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pairwise normalised Euclidean distance between every stock.

    Formula (for stocks i and j with k features):
        d(i,j) = sqrt( Σ_k (x_ik − x_jk)² ) / sqrt(k)

    Dividing by sqrt(k) keeps the distance in [0, 1] regardless of how
    many features are used, making results interpretable across experiments.
    """
    n_features = norm_df.shape[1]
    symbols    = norm_df.index.tolist()
    n          = len(symbols)
    dist_mat   = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            diff = norm_df.iloc[i].values - norm_df.iloc[j].values
            d    = np.sqrt(np.sum(diff ** 2)) / np.sqrt(n_features)
            dist_mat[i, j] = d
            dist_mat[j, i] = d

    dist_df = pd.DataFrame(dist_mat, index=symbols, columns=symbols)
    return dist_df


# ─────────────────────────────────────────────────────────────
# STEP 4 — HIERARCHICAL CLUSTERING
# ─────────────────────────────────────────────────────────────

def cluster_stocks(dist_df: pd.DataFrame,
                   n_clusters: int = 5,
                   method: str = "ward") -> pd.Series:
    """
    Apply agglomerative hierarchical clustering using Ward linkage on
    the precomputed normalised Euclidean distance matrix.

    Ward linkage minimises within-cluster variance at each merge step,
    producing compact, roughly equal-sized clusters — ideal for portfolio
    grouping where you want clearly distinct buckets.

    Returns: Series mapping symbol → cluster label (1-indexed)
    """
    condensed = squareform(dist_df.values, checks=False)
    Z = linkage(condensed, method=method)
    labels = fcluster(Z, t=n_clusters, criterion="maxclust")
    return pd.Series(labels, index=dist_df.index, name="cluster"), Z


def evaluate_clustering(labels: pd.Series,
                         stocks: dict,
                         feat_df: pd.DataFrame) -> dict:
    """
    Evaluate clustering quality two ways:

    1. Sector purity: for each cluster, what fraction of stocks share
       the most common sector? Perfect clustering = 1.0.

    2. Within-cluster vs between-cluster distance ratio (lower = better
       separation). We target < 0.6 for meaningful groupings.
    """
    sector_map = {s: v for s, v in stocks.items() if s in labels.index}
    results = {}

    for c in sorted(labels.unique()):
        members = labels[labels == c].index.tolist()
        sectors = [sector_map.get(m, "Unknown") for m in members]
        most_common = max(set(sectors), key=sectors.count)
        purity = sectors.count(most_common) / len(sectors)
        results[c] = {
            "members":     members,
            "sectors":     sectors,
            "purity":      purity,
            "dominant":    most_common,
            "size":        len(members),
        }

    overall_purity = np.mean([v["purity"] for v in results.values()])
    print(f"\n  Overall cluster purity: {overall_purity:.1%}")
    return results, overall_purity


# ─────────────────────────────────────────────────────────────
# STEP 5 — VISUALISATIONS
# ─────────────────────────────────────────────────────────────

PALETTE = ["#4C9BE8", "#E8834C", "#6BBF5E", "#C65E5E", "#9B59B6",
           "#F1C40F", "#1ABC9C", "#E74C3C"]

def plot_all(dist_df, Z, labels, feat_df, norm_df,
             cluster_info, stocks, price_df, overall_purity):

    fig = plt.figure(figsize=(22, 26), facecolor="#F7F9FC")
    fig.suptitle(
        "Stock Similarity Analysis — Normalised Euclidean Distance\n"
        "Module 3 Assignment",
        fontsize=18, fontweight="bold", y=0.98, color="#1A1A2E"
    )

    gs = gridspec.GridSpec(
        3, 2,
        figure=fig,
        hspace=0.45, wspace=0.35,
        top=0.94, bottom=0.04, left=0.07, right=0.97
    )

    # ── Plot 1: Dendrogram ────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    symbols = dist_df.index.tolist()
    leaf_colors = {
        sym: SECTOR_COLORS.get(stocks.get(sym, ""), "#888888")
        for sym in symbols
    }
    dn = dendrogram(
        Z,
        labels=symbols,
        ax=ax1,
        color_threshold=0,
        above_threshold_color="#AAAAAA",
        leaf_font_size=10,
    )
    # Colour leaf labels by known sector
    for lbl in ax1.get_xticklabels():
        sym = lbl.get_text()
        lbl.set_color(leaf_colors.get(sym, "#333333"))
        lbl.set_fontweight("bold")

    ax1.set_title(
        "Hierarchical Clustering Dendrogram  "
        "(leaf colour = known sector)",
        fontsize=13, pad=10, color="#1A1A2E"
    )
    ax1.set_ylabel("Ward Linkage Distance", fontsize=10)
    ax1.set_facecolor("#FAFBFF")
    ax1.spines[["top","right"]].set_visible(False)

    legend_handles = [
        mpatches.Patch(color=c, label=s)
        for s, c in SECTOR_COLORS.items()
        if s in stocks.values()
    ]
    ax1.legend(handles=legend_handles, loc="upper right",
               fontsize=9, title="Sector", title_fontsize=9)

    # ── Plot 2: Distance Heatmap ──────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    im = ax2.imshow(dist_df.values, cmap="YlOrRd", aspect="auto",
                    vmin=0, vmax=1)
    ax2.set_xticks(range(len(dist_df)))
    ax2.set_yticks(range(len(dist_df)))
    ax2.set_xticklabels(dist_df.columns, rotation=45, ha="right",
                        fontsize=8, fontweight="bold")
    ax2.set_yticklabels(dist_df.index, fontsize=8, fontweight="bold")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04,
                 label="Normalised Euclidean Distance [0–1]")
    ax2.set_title("Pairwise Distance Matrix\n(darker = more similar)",
                  fontsize=12, color="#1A1A2E")

    # ── Plot 3: Feature Scatter — Return vs Volatility ────────
    ax3 = fig.add_subplot(gs[1, 1])
    cluster_ids = sorted(labels.unique())
    for c in cluster_ids:
        members = labels[labels == c].index
        color = PALETTE[(c - 1) % len(PALETTE)]
        ax3.scatter(
            feat_df.loc[members, "annualised_vol"] * 100,
            feat_df.loc[members, "annualised_return"] * 100,
            color=color, s=110, edgecolors="white", linewidths=0.8,
            label=f"Cluster {c}", zorder=3
        )
        for sym in members:
            ax3.annotate(
                sym,
                (feat_df.loc[sym, "annualised_vol"] * 100,
                 feat_df.loc[sym, "annualised_return"] * 100),
                fontsize=7, ha="left", va="bottom",
                xytext=(3, 3), textcoords="offset points", color="#333333"
            )

    ax3.axhline(0, color="#BBBBBB", linewidth=0.8, linestyle="--")
    ax3.set_xlabel("Annualised Volatility (%)", fontsize=10)
    ax3.set_ylabel("Annualised Return (%)", fontsize=10)
    ax3.set_title("Return vs Volatility by Cluster\n(risk-return profile)",
                  fontsize=12, color="#1A1A2E")
    ax3.legend(fontsize=8, loc="upper left")
    ax3.set_facecolor("#FAFBFF")
    ax3.spines[["top","right"]].set_visible(False)

    # ── Plot 4: Cluster Purity Bar Chart ─────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    cluster_ids_sorted = sorted(cluster_info.keys())
    purities = [cluster_info[c]["purity"] for c in cluster_ids_sorted]
    sizes    = [cluster_info[c]["size"]    for c in cluster_ids_sorted]
    colors   = [PALETTE[(c-1) % len(PALETTE)] for c in cluster_ids_sorted]
    bars = ax4.bar(
        [f"Cluster {c}\n({cluster_info[c]['dominant']})\n"
         f"n={cluster_info[c]['size']}"
         for c in cluster_ids_sorted],
        [p * 100 for p in purities],
        color=colors, edgecolor="white", linewidth=1.2
    )
    ax4.axhline(100 / len(SECTOR_COLORS), color="#CC0000",
                linestyle="--", linewidth=1,
                label=f"Random baseline ({100/len(SECTOR_COLORS):.0f}%)")
    ax4.set_ylim(0, 115)
    ax4.set_ylabel("Sector Purity (%)", fontsize=10)
    ax4.set_title(
        f"Cluster Purity by Sector  (Overall: {overall_purity:.1%})\n"
        "How well each cluster maps to a known sector",
        fontsize=12, color="#1A1A2E"
    )
    for bar, p in zip(bars, purities):
        ax4.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1.5,
                 f"{p:.0%}", ha="center", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.set_facecolor("#FAFBFF")
    ax4.spines[["top","right"]].set_visible(False)

    # ── Plot 5: Normalised Feature Radar / Parallel Coords ───
    ax5 = fig.add_subplot(gs[2, 1])
    feat_cols = norm_df.columns.tolist()
    short_names = {
        "annualised_return": "Return",
        "annualised_vol":    "Volatility",
        "sharpe_proxy":      "Sharpe",
        "max_drawdown":      "Max DD",
        "ma3_slope":         "MA3",
        "ma12_slope":        "MA12",
        "skewness":          "Skew",
    }
    x = range(len(feat_cols))

    for c in cluster_ids:
        members = labels[labels == c].index
        color = PALETTE[(c - 1) % len(PALETTE)]
        mean_profile = norm_df.loc[members].mean()
        ax5.plot(x, mean_profile.values, marker="o", color=color,
                 linewidth=2, markersize=5, label=f"Cluster {c}", alpha=0.85)
        ax5.fill_between(x, mean_profile.values, alpha=0.08, color=color)

    ax5.set_xticks(list(x))
    ax5.set_xticklabels([short_names.get(f, f) for f in feat_cols],
                        fontsize=9, rotation=25, ha="right")
    ax5.set_ylim(-0.05, 1.10)
    ax5.set_ylabel("Normalised Feature Value [0–1]", fontsize=10)
    ax5.set_title("Mean Feature Profile per Cluster\n"
                  "(what makes each cluster distinct)",
                  fontsize=12, color="#1A1A2E")
    ax5.legend(fontsize=8, loc="upper right")
    ax5.set_facecolor("#FAFBFF")
    ax5.spines[["top","right"]].set_visible(False)

    plt.savefig(CHART_PATH, dpi=150, bbox_inches="tight")
    print(f"\n  Charts saved → {CHART_PATH}")
    plt.close()


# ─────────────────────────────────────────────────────────────
# STEP 6 — SAMPLE DATA FALLBACK (no API key needed for testing)
# ─────────────────────────────────────────────────────────────

def generate_sample_data(stocks: dict, n_months: int = 60,
                          seed: int = 42) -> dict[str, pd.DataFrame]:
    """
    Synthetic monthly prices that mimic real sector behaviour.
    Use this when you don't have an Alpha Vantage key yet.

    Sector drift / vol assumptions (monthly):
      Technology: μ=+1.5%, σ=6%   (high growth, high vol)
      Finance:    μ=+0.7%, σ=4%
      Healthcare: μ=+0.8%, σ=3.5%
      Energy:     μ=+0.4%, σ=5%   (cyclical)
      Consumer:   μ=+0.6%, σ=3%   (defensive)
    """
    rng = np.random.default_rng(seed)
    params = {
        "Technology": (0.015, 0.060),
        "Finance":    (0.007, 0.040),
        "Healthcare": (0.008, 0.035),
        "Energy":     (0.004, 0.050),
        "Consumer":   (0.006, 0.030),
    }

    dates = pd.date_range(end="2024-12-31", periods=n_months, freq="ME")
    raw = {}
    for sym, sector in stocks.items():
        mu, sigma = params[sector]
        # Add small idiosyncratic noise so stocks within a sector differ slightly
        idio_mu  = rng.normal(0, 0.002)
        idio_sig = rng.uniform(0.005, 0.015)

        # Shared sector shock + idiosyncratic return
        sector_shock = rng.normal(mu, sigma, n_months)
        idio_shock   = rng.normal(idio_mu, idio_sig, n_months)
        monthly_ret  = sector_shock + idio_shock

        prices = 100 * np.cumprod(1 + monthly_ret)
        df = pd.DataFrame({"close": prices}, index=dates)
        raw[sym] = df

    return raw


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

def main(use_sample_data: bool = True):
    print("=" * 60)
    print("  Module 3 — Stock Similarity Clustering")
    print("=" * 60)

    # 1. Data collection
    print("\n[1] Collecting data …")
    if use_sample_data or API_KEY == "YOUR_ALPHA_VANTAGE_API_KEY":
        print("  Using synthetic sample data (set use_sample_data=False")
        print("  and add your Alpha Vantage key to run on real data).")
        raw = generate_sample_data(STOCKS)
    else:
        raw = load_all_stocks(STOCKS, API_KEY)

    if not raw:
        print("  ERROR: No data collected. Check API key / network.")
        return

    # 2. Clean & align
    print("\n[2] Cleaning data …")
    price_df = clean_and_align(raw, lookback_years=5)

    # Keep only stocks present after cleaning
    valid = [s for s in STOCKS if s in price_df.columns]
    stocks_clean = {s: STOCKS[s] for s in valid}

    # 3. Feature engineering
    print("\n[3] Engineering features …")
    feat_df = engineer_features(price_df[valid])
    print(feat_df.round(4).to_string())

    # 4. Normalise
    print("\n[4] Normalising features (min-max) …")
    norm_df = min_max_normalise(feat_df)

    # 5. Normalised Euclidean distance
    print("\n[5] Computing normalised Euclidean distance matrix …")
    dist_df = normalised_euclidean_distance(norm_df)
    print(f"\n  Distance range: [{dist_df.values[dist_df.values > 0].min():.4f}, "
          f"{dist_df.values.max():.4f}]")
    print(f"  Mean pairwise distance: {dist_df.values[np.triu_indices_from(dist_df.values, k=1)].mean():.4f}")

    # 6. Cluster
    n_clusters = len(set(stocks_clean.values()))   # match number of sectors
    print(f"\n[6] Clustering into {n_clusters} groups (Ward linkage) …")
    labels, Z = cluster_stocks(dist_df, n_clusters=n_clusters)
    print("\n  Cluster assignments:")
    for sym in sorted(labels.index):
        print(f"    {sym:6s} → Cluster {labels[sym]}  (true sector: {stocks_clean[sym]})")

    # 7. Evaluate
    print("\n[7] Evaluating …")
    cluster_info, overall_purity = evaluate_clustering(labels, stocks_clean, feat_df)
    for c, info in cluster_info.items():
        print(f"  Cluster {c} [{info['dominant']:10s}] — "
              f"purity {info['purity']:.0%} — members: {', '.join(info['members'])}")

    # 8. Plot
    print("\n[8] Generating charts …")
    plot_all(dist_df, Z, labels, feat_df, norm_df,
             cluster_info, stocks_clean, price_df, overall_purity)

    print("\n  Done. Review 'stock_analysis_charts.png' for full results.")
    print("=" * 60)


if __name__ == "__main__":
    # Set use_sample_data=False and add your API key above to use real data
    main(use_sample_data=False)