from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

DB_PATH = Path("data/processed/supply_chain.duckdb")

st.set_page_config(
    page_title="Supply Chain Delay & Supplier Risk Intelligence",
    layout="wide",
)


@st.cache_data
def load_shipments_view() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        query = """
        select
            fs.shipment_id,
            fs.po_id,
            ds.supplier_name,
            ds.region,
            ds.tier,
            dw.warehouse_name,
            fs.carrier,
            fs.transport_mode,
            fs.ship_date,
            fs.actual_delivery_date,
            fs.schedule_variance_days,
            fs.is_on_time,
            fs.is_in_full,
            fs.is_otif,
            fs.damage_flag,
            fs.delay_reason_clean,
            fs.rolling_10_otif_pct
        from main_marts.fact_shipments fs
        left join main_marts.dim_supplier ds
            on fs.supplier_key = ds.supplier_key
        left join main_marts.dim_warehouse dw
            on fs.warehouse_key = dw.warehouse_key
        """
        return con.execute(query).df()


st.title("Supply Chain Delay & Supplier Risk Intelligence")

df = load_shipments_view()
if df.empty:
    st.warning("DuckDB mart tables not found yet. Run `uv run python -m flows.run_pipeline` first.")
    st.stop()

with st.sidebar:
    st.header("Filters")
    regions = sorted(df["region"].dropna().unique().tolist())
    modes = sorted(df["transport_mode"].dropna().unique().tolist())
    reasons = sorted(df["delay_reason_clean"].dropna().unique().tolist())

    selected_regions = st.multiselect("Region", regions, default=regions)
    selected_modes = st.multiselect("Transport Mode", modes, default=modes)
    selected_reasons = st.multiselect("Delay Reason", reasons, default=reasons)

filtered = df[
    df["region"].isin(selected_regions)
    & df["transport_mode"].isin(selected_modes)
    & df["delay_reason_clean"].isin(selected_reasons)
]

delivered = filtered[filtered["actual_delivery_date"].notna()]
otif_rate = 100.0 * delivered["is_otif"].mean() if len(delivered) > 0 else 0.0
avg_variance = delivered["schedule_variance_days"].mean() if len(delivered) > 0 else 0.0
damaged_count = int(filtered["damage_flag"].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Shipments", f"{len(filtered):,}")
c2.metric("Delivered OTIF %", f"{otif_rate:.1f}%")
c3.metric("Avg Schedule Variance (Days)", f"{avg_variance:+.2f}")
c4.metric("Damaged Shipments", f"{damaged_count:,}")

st.subheader("Delay Reasons Breakdown")
reason_counts = (
    filtered.groupby("delay_reason_clean", as_index=False)["shipment_id"]
    .count()
    .rename(columns={"shipment_id": "shipments"})
    .sort_values("shipments", ascending=False)
)
st.bar_chart(reason_counts.set_index("delay_reason_clean"))

st.subheader("Shipment Detail (Sample)")
st.dataframe(filtered.head(100), use_container_width=True)
