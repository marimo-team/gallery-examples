# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair==6.4.0",
#     "duckdb==2.0.1",
#     "marimo",
#     "pandas==3.1.2",
# ]
# ///

import marimo

__generated_with = "0.18.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import duckdb
    import altair as alt

    return alt, duckdb, mo


@app.cell
def _(mo):
    mo.md(r"""
    # BTC order books on Hyperliquid and Lighter

    Hyperliquid and Lighter both list a BTC perpetual. This notebook reads one week of
    10-second order book snapshots from both venues, straight from public Parquet files with DuckDB,
    and compares what a trader sees at the top of each book: the bid-ask spread and the
    resting size near the mid price.

    No account or API key is needed. The data is the free
    [0xArchive Hyperliquid and Lighter market data sample](https://huggingface.co/datasets/0xArchive/hyperliquid-lighter-market-data-sample)
    on Hugging Face: 10 levels per side, one snapshot every 10 seconds, 9 to 15 November 2026 (UTC).
    """)
    return


@app.cell
def _(mo):
    days = [f"2026-11-{d:02d}" for d in range(9, 16)]
    day_picker = mo.ui.multiselect(
        options=days, value=days[:2], label="Days to load (each day is about 8,640 snapshots per venue)"
    )
    day_picker
    return (day_picker,)


@app.cell
def _(day_picker, duckdb, mo):
    BASE = (
        "https://huggingface.co/datasets/0xArchive/"
        "hyperliquid-lighter-market-data-sample/resolve/main"
    )
    mo.stop(not day_picker.value, mo.md("Pick at least one day."))

    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs;")

    def files(venue):
        return [f"{BASE}/{venue}/orderbook_top10_10s/BTC/{d}.parquet" for d in sorted(day_picker.value)]

    def venue_sql(venue):
        file_list = ", ".join(f"'{f}'" for f in files(venue))
        return f"""
        select
            '{venue}' as venue,
            time_bucket(interval 10 second, strptime(timestamp, ['%Y-%m-%dT%H:%M:%S.%gZ', '%Y-%m-%dT%H:%M:%SZ'])) as ts,
            cast(bids[1].px as double) as best_bid,
            cast(asks[1].px as double) as best_ask,
            cast(bids[1].sz as double) as bid_size_btc,
            cast(asks[1].sz as double) as ask_size_btc,
            list_sum(list_transform(bids, lambda lv: cast(lv.sz as double))) as bid_depth10_btc,
            list_sum(list_transform(asks, lambda lv: cast(lv.sz as double))) as ask_depth10_btc
        from read_parquet([{file_list}])
        where len(bids) > 0 and len(asks) > 0
        """

    raw_books = con.sql(f"""
        with raw as ({venue_sql('hyperliquid')} union all {venue_sql('lighter')})
        select
            *,
            (best_bid + best_ask) / 2 as mid,
            (best_ask - best_bid) / ((best_bid + best_ask) / 2) * 1e4 as spread_bps,
            (bid_size_btc + ask_size_btc) * (best_bid + best_ask) / 2 as top_level_usd,
            (bid_depth10_btc + ask_depth10_btc) * (best_bid + best_ask) / 2 as depth10_usd
        from raw
        order by ts, venue
    """).df()

    # Drop snapshots where best bid >= best ask; the summary note counts them.
    crossed = raw_books[raw_books["best_bid"] >= raw_books["best_ask"]]
    books = raw_books[raw_books["best_bid"] < raw_books["best_ask"]].reset_index(drop=True)
    return books, crossed


@app.cell
def _(books, crossed, mo):
    summary = (
        books.groupby("venue")
        .agg(
            snapshots=("ts", "count"),
            median_spread_bps=("spread_bps", "median"),
            p95_spread_bps=("spread_bps", lambda s: s.quantile(0.95)),
            median_top_level_usd=("top_level_usd", "median"),
            median_10_level_usd=("depth10_usd", "median"),
        )
        .round(2)
        .reset_index()
    )
    note = (
        f"{len(crossed)} snapshot(s) where the best bid was at or above the best ask are left out."
        if len(crossed)
        else "Every snapshot in the selected days has a best bid below the best ask."
    )
    mo.vstack(
        [
            mo.md("## Summary for the selected days"),
            mo.ui.table(summary, selection=None),
            mo.md(f"<small>{note} Sizes are in USD at the mid price.</small>"),
        ]
    )
    return


@app.cell
def _(mo):
    metric = mo.ui.dropdown(
        options={
            "Spread (bps of mid)": "spread_bps",
            "Size at best bid + best ask (USD)": "top_level_usd",
            "Size in top 10 levels, both sides (USD)": "depth10_usd",
        },
        value="Spread (bps of mid)",
        label="Metric",
    )
    resample = mo.ui.dropdown(
        options=["10s", "1min", "5min", "15min", "1h"], value="5min", label="Median over"
    )
    mo.hstack([metric, resample], justify="start")
    return metric, resample


@app.cell
def _(alt, books, metric, mo, resample):
    series = (
        books.set_index("ts")
        .groupby("venue")[metric.value]
        .resample(resample.value)
        .median()
        .reset_index()
    )
    chart = (
        alt.Chart(series)
        .mark_line(strokeWidth=1.5)
        .encode(
            x=alt.X("ts:T", title="Time (UTC)"),
            y=alt.Y(f"{metric.value}:Q", title=metric.selected_key),
            color=alt.Color("venue:N", title="Venue"),
            tooltip=["venue", "ts:T", alt.Tooltip(f"{metric.value}:Q", format=",.2f")],
        )
        .properties(height=320, width="container")
        .interactive(bind_y=False)
    )
    mo.ui.altair_chart(chart)
    return


@app.cell
def _(books, mo):
    paired = books.pivot_table(index="ts", columns="venue", values="spread_bps").dropna()
    rounded = paired.round(4)
    hl_tighter = (rounded["hyperliquid"] < rounded["lighter"]).mean() * 100
    lighter_tighter = (rounded["lighter"] < rounded["hyperliquid"]).mean() * 100
    hl_mid = books.loc[books["venue"] == "hyperliquid", "mid"].median()
    one_tick_bps = 1 / hl_mid * 1e4
    mo.md(
        f"""
        ## Head to head

        Across **{len(paired):,}** 10-second buckets where both venues have a snapshot,
        Hyperliquid quotes the tighter BTC spread **{hl_tighter:.1f}%** of the time and
        Lighter **{lighter_tighter:.1f}%** of the time.

        Price levels differ: Hyperliquid's BTC book sits on whole-dollar levels and Lighter's
        on 10-cent levels, so a one-level Hyperliquid spread is about {one_tick_bps:.2f} bps at the
        median mid of ${hl_mid:,.0f}. Tick size sets a floor on the spread, so this shows how
        each book is quoted, not which venue is better. Trading fees and size beyond 10 levels
        are not included.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Going further

    The same sample also holds trades, 1-minute candles, funding and open interest for both
    venues, a few Hyperliquid HIP-3 markets, and an hour of order-level book data. The
    [0xArchive API](https://docs.0xarchive.io) covers every perp and spot market on both
    venues, with Hyperliquid order books back to April 2023, and needs a key.
    """)
    return


if __name__ == "__main__":
    app.run()
