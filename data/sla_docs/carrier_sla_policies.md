# Carrier SLA & Delay Policies

- **Grace Days**: `SEA` and `RAIL` shipments have a 2-day grace window past `promised_delivery_date`; `AIR` and `ROAD` shipments have a 1-day grace window.
- **In-Full Rule**: `SLA_TIER1` suppliers require at least 98.0% of `shipped_qty` received (`received_qty / shipped_qty >= 0.98`); all other SLA tiers require 100% fill (`received_qty == shipped_qty`).
- **OTIF Rule**: A delivered shipment is OTIF only when it is On-Time, In-Full, and `damage_flag` is false.
- **Escalation**: Shipments with `PORT_CONGESTION` or `CUSTOMS_HOLD` delayed by more than 3 days beyond grace require ops escalation; any PO expedite or hold costing over $2,500 requires explicit human approval.