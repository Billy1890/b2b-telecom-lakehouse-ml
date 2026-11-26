from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


# Synthetic B2B service catalog (generic industry tiers, zero proprietary names)
SERVICE_CATALOG: dict[str, dict[str, Any]] = {
    "Fiber_Dedicated": {
        "code": "SVC_FIB",
        "bandwidths": [100, 250, 500, 1000, 2500],
        "base_mrc": {100: 1800, 250: 3100, 500: 4900, 1000: 7800, 2500: 13500},
        "init_weight": 0.30,
        "monthly_trend": 0.0035,
    },
    "Managed_SDWAN": {
        "code": "SVC_SDW",
        "bandwidths": [100, 250, 500, 1000],
        "base_mrc": {100: 2400, 250: 4100, 500: 6400, 1000: 9800},
        "init_weight": 0.16,
        "monthly_trend": 0.0065,
    },
    "Enterprise_Voice": {
        "code": "SVC_VOC",
        "bandwidths": [30, 60, 120, 240],  # voice channel equivalents
        "base_mrc": {30: 950, 60: 1650, 120: 2900, 240: 5100},
        "init_weight": 0.22,
        "monthly_trend": -0.0020,
    },
    "Private_VPN": {
        "code": "SVC_VPN",
        "bandwidths": [50, 100, 250, 500, 1000],
        "base_mrc": {50: 1600, 100: 2700, 250: 4400, 500: 6900, 1000: 10800},
        "init_weight": 0.20,
        "monthly_trend": -0.0030,
    },
    "Cloud_Interconnect": {
        "code": "SVC_CLD",
        "bandwidths": [500, 1000, 2500, 5000],
        "base_mrc": {500: 5600, 1000: 8900, 2500: 15200, 5000: 24500},
        "init_weight": 0.12,
        "monthly_trend": 0.0075,
    },
}

MIGRATION_TARGETS: dict[str, list[tuple[str, float]]] = {
    "Private_VPN": [("Managed_SDWAN", 0.60), ("Fiber_Dedicated", 0.25), ("Cloud_Interconnect", 0.15)],
    "Enterprise_Voice": [("Fiber_Dedicated", 0.50), ("Managed_SDWAN", 0.50)],
    "Fiber_Dedicated": [("Managed_SDWAN", 0.45), ("Cloud_Interconnect", 0.35), ("Fiber_Dedicated", 0.20)],
    "Managed_SDWAN": [("Cloud_Interconnect", 0.60), ("Managed_SDWAN", 0.40)],
    "Cloud_Interconnect": [("Cloud_Interconnect", 0.70), ("Managed_SDWAN", 0.30)],
}


def load_config(config_path: str | Path = "configs/pipeline_config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _pick_bandwidth_and_mrc(
    rng: np.random.Generator, families: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bws = np.empty(len(families), dtype=np.int64)
    mrcs = np.empty(len(families), dtype=np.float64)
    codes = np.empty(len(families), dtype=object)

    for fam, spec in SERVICE_CATALOG.items():
        mask = families == fam
        n = int(mask.sum())
        if n == 0:
            continue
        chosen_bw = rng.choice(spec["bandwidths"], size=n)
        base = np.array([spec["base_mrc"][int(b)] for b in chosen_bw], dtype=np.float64)
        # +/- 8% contract rate variance
        noise = rng.normal(1.0, 0.08, size=n).clip(0.80, 1.25)
        bws[mask] = chosen_bw
        mrcs[mask] = np.round(base * noise, 2)
        codes[mask] = [f"{spec['code']}_{int(b)}M" for b in chosen_bw]

    return bws, mrcs, codes


def generate_accounts(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    n = int(cfg["generator"]["num_accounts"])
    start_dt = pd.Timestamp(cfg["generator"]["start_date"])
    end_dt = pd.Timestamp(cfg["generator"]["end_date"])
    months = pd.date_range(start_dt, end_dt, freq="MS")

    segments = rng.choice(
        ["Enterprise", "MidMarket", "SMB", "PublicSector"],
        size=n,
        p=[0.22, 0.30, 0.36, 0.12],
    )
    verticals = rng.choice(
        ["Finance", "Logistics", "Healthcare", "Retail", "Hospitality", "Technology", "Manufacturing"],
        size=n,
        p=[0.18, 0.16, 0.12, 0.17, 0.12, 0.15, 0.10],
    )
    regions = rng.choice(
        ["Region_Central", "Region_North", "Region_East", "Region_West"],
        size=n,
        p=[0.40, 0.25, 0.20, 0.15],
    )

    # Map each region to dedicated Account Managers for Power BI RLS testing
    region_am_prefix = {
        "Region_Central": "AM_CEN",
        "Region_North": "AM_NTH",
        "Region_East": "AM_EST",
        "Region_West": "AM_WST",
    }
    am_nums = rng.integers(1, 6, size=n)
    account_managers = [f"{region_am_prefix[r]}_{num:02d}" for r, num in zip(regions, am_nums)]

    # 45% pre-existing active base; 55% acquired across the observation window
    pre_existing_months = pd.date_range("2021-01-01", "2022-12-01", freq="MS")
    is_legacy = rng.random(n) < 0.45
    start_months = np.where(
        is_legacy,
        rng.choice(pre_existing_months, size=n),
        rng.choice(months[:-2], size=n),
    )
    start_months = pd.to_datetime(start_months)

    contract_terms = rng.choice([12, 24, 36], size=n, p=[0.35, 0.45, 0.20])

    # Segment-aware discount ranges
    seg_discount_mean = {"Enterprise": 0.18, "PublicSector": 0.14, "MidMarket": 0.11, "SMB": 0.06}
    base_discounts = np.array([seg_discount_mean[s] for s in segments])
    discount_pct = np.round(np.clip(rng.normal(base_discounts, 0.04), 0.0, 0.35), 4)

    families = list(SERVICE_CATALOG.keys())
    weights = [SERVICE_CATALOG[f]["init_weight"] for f in families]
    init_family = rng.choice(families, size=n, p=weights)
    init_bw, init_gross_mrc, init_code = _pick_bandwidth_and_mrc(rng, init_family)

    # Assign lifecycle migrations (~26% of accounts)
    will_migrate = rng.random(n) < 0.26
    mig_offsets = rng.integers(4, 28, size=n)
    migration_months = pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns]")
    mig_candidates = start_months + pd.to_timedelta(mig_offsets * 30, unit="D")
    mig_candidates = mig_candidates.to_period("M").to_timestamp()
    valid_mig = will_migrate & (mig_candidates >= start_dt + pd.DateOffset(months=2)) & (mig_candidates <= end_dt - pd.DateOffset(months=1))
    migration_months.loc[valid_mig] = mig_candidates[valid_mig]

    to_family = init_family.copy()
    for src_fam, targets in MIGRATION_TARGETS.items():
        mask = valid_mig & (init_family == src_fam)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        t_names = [t[0] for t in targets]
        t_probs = [t[1] for t in targets]
        to_family[mask] = rng.choice(t_names, size=cnt, p=t_probs)

    to_bw, to_gross_mrc, to_code = _pick_bandwidth_and_mrc(rng, to_family)
    # Bias migrations slightly upward in MRC (realistic commercial upsell/modernization)
    to_gross_mrc = np.where(valid_mig, np.round(to_gross_mrc * rng.uniform(0.95, 1.18, size=n), 2), init_gross_mrc)

    # Assign churn (~32% of accounts churn during window; SMB churns faster than Enterprise)
    seg_churn_prob = {"Enterprise": 0.18, "PublicSector": 0.15, "MidMarket": 0.30, "SMB": 0.44}
    churn_probs = np.array([seg_churn_prob[s] for s in segments])
    will_churn = rng.random(n) < churn_probs
    churn_offsets = rng.integers(6, 40, size=n)
    churn_candidates = (start_months + pd.to_timedelta(churn_offsets * 30, unit="D")).to_period("M").to_timestamp()
    valid_churn = will_churn & (churn_candidates >= start_dt + pd.DateOffset(months=1)) & (churn_candidates <= end_dt)
    # Ensure churn never happens before migration
    valid_churn = valid_churn & (~valid_mig | (churn_candidates > migration_months + pd.DateOffset(months=2)))

    churn_months = pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns]")
    churn_months.loc[valid_churn] = churn_candidates[valid_churn]

    return pd.DataFrame(
        {
            "account_id": [f"ACC_{i:06d}" for i in range(1, n + 1)],
            "customer_segment": segments,
            "industry_vertical": verticals,
            "region": regions,
            "account_manager_id": account_managers,
            "contract_start_month": start_months,
            "contract_term_months": contract_terms,
            "base_discount_pct": discount_pct,
            "initial_service_family": init_family,
            "initial_product_code": init_code,
            "initial_bandwidth_mbps": init_bw,
            "initial_gross_mrc": init_gross_mrc,
            "migration_month": migration_months,
            "migrated_service_family": np.where(valid_mig, to_family, None),
            "migrated_product_code": np.where(valid_mig, to_code, None),
            "migrated_bandwidth_mbps": np.where(valid_mig, to_bw, np.nan),
            "migrated_gross_mrc": np.where(valid_mig, to_gross_mrc, np.nan),
            "churn_month": churn_months,
        }
    )


def generate_monthly_billing(
    accounts: pd.DataFrame, cfg: dict[str, Any], rng: np.random.Generator
) -> pd.DataFrame:
    months = pd.date_range(cfg["generator"]["start_date"], cfg["generator"]["end_date"], freq="MS")

    # Calendar seasonality: Q4 enterprise renewal surge, Q3 summer dip
    month_seasonality = {
        1: 0.99, 2: 0.98, 3: 1.01, 4: 1.00, 5: 1.01, 6: 1.02,
        7: 0.96, 8: 0.95, 9: 1.00, 10: 1.03, 11: 1.05, 12: 1.07,
    }

    start_arr = accounts["contract_start_month"].to_numpy()
    mig_arr = accounts["migration_month"].to_numpy()
    churn_arr = accounts["churn_month"].to_numpy()
    has_mig = ~pd.isna(mig_arr)
    has_churn = ~pd.isna(churn_arr)

    frames: list[pd.DataFrame] = []
    for m_idx, m_dt in enumerate(months):
        m_np = np.datetime64(m_dt)
        active = (start_arr <= m_np) & (~has_churn | (m_np < churn_arr))
        if not active.any():
            continue

        sub = accounts.loc[active]
        migrated = has_mig[active] & (mig_arr[active] <= m_np)

        fam = np.where(migrated, sub["migrated_service_family"], sub["initial_service_family"])
        pcode = np.where(migrated, sub["migrated_product_code"], sub["initial_product_code"])
        bw = np.where(migrated, sub["migrated_bandwidth_mbps"], sub["initial_bandwidth_mbps"]).astype(np.int64)
        base_gross = np.where(migrated, sub["migrated_gross_mrc"], sub["initial_gross_mrc"]).astype(np.float64)

        # Apply family macro trend + calendar seasonality + subtle account volatility
        trend_rates = np.array([SERVICE_CATALOG[f]["monthly_trend"] for f in fam])
        macro_mult = ((1.0 + trend_rates) ** m_idx) * month_seasonality[m_dt.month]
        monthly_noise = rng.normal(1.0, 0.015, size=len(sub))

        gross_mrc = np.round(base_gross * macro_mult * monthly_noise, 2)
        disc = np.clip(sub["base_discount_pct"].to_numpy() + rng.normal(0.0, 0.005, size=len(sub)), 0.0, 0.40)
        disc = np.round(disc, 4)
        net_mrc = np.round(gross_mrc * (1.0 - disc), 2)
        voa = np.round(net_mrc * sub["contract_term_months"].to_numpy(), 2)

        frames.append(
            pd.DataFrame(
                {
                    "billing_month": m_dt,
                    "account_id": sub["account_id"].to_numpy(),
                    "service_family": fam,
                    "product_code": pcode,
                    "bandwidth_mbps": bw,
                    "gross_mrc": gross_mrc,
                    "discount_pct": disc,
                    "net_mrc": net_mrc,
                    "voa": voa,
                    "billing_record_type": "STANDARD_BILLING",
                }
            )
        )

    billing = pd.concat(frames, ignore_index=True)

    # Inject realistic negative accounting adjustments (~3% credit notes) & retro debits (~1% spikes)
    n_rows = len(billing)
    credit_idx = rng.choice(n_rows, size=int(n_rows * 0.03), replace=False)
    credits = billing.iloc[credit_idx].copy()
    credit_ratio = rng.uniform(0.15, 0.85, size=len(credits))
    credits["gross_mrc"] = -np.round(credits["gross_mrc"] * credit_ratio, 2)
    credits["net_mrc"] = -np.round(credits["net_mrc"] * credit_ratio, 2)
    credits["voa"] = 0.0
    credits["billing_record_type"] = "CREDIT_ADJUSTMENT"

    debit_idx = rng.choice(n_rows, size=int(n_rows * 0.01), replace=False)
    debits = billing.iloc[debit_idx].copy()
    debit_mult = rng.uniform(0.50, 2.20, size=len(debits))
    debits["gross_mrc"] = np.round(debits["gross_mrc"] * debit_mult, 2)
    debits["net_mrc"] = np.round(debits["net_mrc"] * debit_mult, 2)
    debits["voa"] = 0.0
    debits["billing_record_type"] = "RETRO_DEBIT"

    return pd.concat([billing, credits, debits], ignore_index=True)


def generate_service_requests(
    accounts: pd.DataFrame, cfg: dict[str, Any], rng: np.random.Generator
) -> pd.DataFrame:
    start_dt = pd.Timestamp(cfg["generator"]["start_date"])
    end_dt = pd.Timestamp(cfg["generator"]["end_date"])
    dirty_completed = ["Completed", "COMPLETED", "completed ", "Complete"]

    records: list[pd.DataFrame] = []

    # 1. Gross Adds (NEW_INSTALL) inside observation window
    new_accts = accounts.loc[accounts["contract_start_month"] >= start_dt].copy()
    if not new_accts.empty:
        day_offset = pd.to_timedelta(rng.integers(0, 25, size=len(new_accts)), unit="D")
        lead_days = pd.to_timedelta(rng.integers(2, 18, size=len(new_accts)), unit="D")
        created = new_accts["contract_start_month"] + day_offset
        records.append(
            pd.DataFrame(
                {
                    "account_id": new_accts["account_id"].to_numpy(),
                    "created_date": created,
                    "completed_date": created + lead_days,
                    "sr_type": "NEW_INSTALL",
                    "from_service_family": None,
                    "to_service_family": new_accts["initial_service_family"].to_numpy(),
                    "from_product_code": None,
                    "to_product_code": new_accts["initial_product_code"].to_numpy(),
                    "mrc_delta": np.round(
                        new_accts["initial_gross_mrc"] * (1.0 - new_accts["base_discount_pct"]), 2
                    ).to_numpy(),
                    "sr_status": rng.choice(dirty_completed, size=len(new_accts), p=[0.65, 0.15, 0.12, 0.08]),
                }
            )
        )

    # 2. Migrations (UPGRADE_MIGRATION / DOWNGRADE_MIGRATION)
    mig_accts = accounts.loc[accounts["migration_month"].notna()].copy()
    if not mig_accts.empty:
        day_offset = pd.to_timedelta(rng.integers(0, 25, size=len(mig_accts)), unit="D")
        lead_days = pd.to_timedelta(rng.integers(3, 21, size=len(mig_accts)), unit="D")
        created = mig_accts["migration_month"] + day_offset
        old_net = mig_accts["initial_gross_mrc"] * (1.0 - mig_accts["base_discount_pct"])
        new_net = mig_accts["migrated_gross_mrc"] * (1.0 - mig_accts["base_discount_pct"])
        delta = np.round((new_net - old_net).to_numpy(), 2)
        sr_types = np.where(delta >= 0, "UPGRADE_MIGRATION", "DOWNGRADE_MIGRATION")
        records.append(
            pd.DataFrame(
                {
                    "account_id": mig_accts["account_id"].to_numpy(),
                    "created_date": created,
                    "completed_date": created + lead_days,
                    "sr_type": sr_types,
                    "from_service_family": mig_accts["initial_service_family"].to_numpy(),
                    "to_service_family": mig_accts["migrated_service_family"].to_numpy(),
                    "from_product_code": mig_accts["initial_product_code"].to_numpy(),
                    "to_product_code": mig_accts["migrated_product_code"].to_numpy(),
                    "mrc_delta": delta,
                    "sr_status": rng.choice(dirty_completed, size=len(mig_accts), p=[0.65, 0.15, 0.12, 0.08]),
                }
            )
        )

    # 3. Churn (CANCELLATION)
    churn_accts = accounts.loc[accounts["churn_month"].notna()].copy()
    if not churn_accts.empty:
        day_offset = pd.to_timedelta(rng.integers(0, 25, size=len(churn_accts)), unit="D")
        lead_days = pd.to_timedelta(rng.integers(1, 14, size=len(churn_accts)), unit="D")
        created = churn_accts["churn_month"] + day_offset
        active_fam = np.where(
            churn_accts["migration_month"].notna(),
            churn_accts["migrated_service_family"],
            churn_accts["initial_service_family"],
        )
        active_code = np.where(
            churn_accts["migration_month"].notna(),
            churn_accts["migrated_product_code"],
            churn_accts["initial_product_code"],
        )
        active_gross = np.where(
            churn_accts["migration_month"].notna(),
            churn_accts["migrated_gross_mrc"],
            churn_accts["initial_gross_mrc"],
        )
        lost_net = -np.round(active_gross * (1.0 - churn_accts["base_discount_pct"].to_numpy()), 2)
        records.append(
            pd.DataFrame(
                {
                    "account_id": churn_accts["account_id"].to_numpy(),
                    "created_date": created,
                    "completed_date": created + lead_days,
                    "sr_type": "CANCELLATION",
                    "from_service_family": active_fam,
                    "to_service_family": None,
                    "from_product_code": active_code,
                    "to_product_code": None,
                    "mrc_delta": lost_net,
                    "sr_status": rng.choice(dirty_completed, size=len(churn_accts), p=[0.65, 0.15, 0.12, 0.08]),
                }
            )
        )

    sr_df = pd.concat(records, ignore_index=True)

    # 4. Inject noisy non-completed SRs (~6%) and admin-code migrations (~2%) to test Silver rules
    noise_sample = sr_df.sample(frac=0.06, random_state=int(cfg["generator"]["seed"])).copy()
    noise_sample["sr_status"] = rng.choice(["Cancelled", "Pending", "Rejected"], size=len(noise_sample))
    noise_sample["completed_date"] = pd.NaT

    admin_sample = sr_df.loc[sr_df["sr_type"].str.contains("MIGRATION")].sample(
        frac=0.08, random_state=int(cfg["generator"]["seed"])
    ).copy()
    admin_sample["to_product_code"] = "SVC_ADMIN_00"
    admin_sample["mrc_delta"] = 0.0

    sr_df = pd.concat([sr_df, noise_sample, admin_sample], ignore_index=True)
    sr_df = sr_df.loc[sr_df["created_date"] <= end_dt].reset_index(drop=True)
    sr_df.insert(0, "sr_id", [f"SR_{i:07d}" for i in range(1, len(sr_df) + 1)])

    # 5. Inject ~2% exact duplicate SR rows to validate Bronze->Silver deduplication
    dupes = sr_df.sample(frac=0.02, random_state=int(cfg["generator"]["seed"]))
    return pd.concat([sr_df, dupes], ignore_index=True)


def run_generator(env: str = "local", config_path: str = "configs/pipeline_config.yaml") -> Path:
    cfg = load_config(config_path)
    rng = np.random.default_rng(int(cfg["generator"]["seed"]))

    out_dir = Path(
        cfg["paths"]["databricks"]["raw_volume"] if env == "databricks" else cfg["paths"]["local"]["raw"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    accounts = generate_accounts(cfg, rng)
    billing = generate_monthly_billing(accounts, cfg, rng)
    service_requests = generate_service_requests(accounts, cfg, rng)

    # Drop internal helper columns from accounts so raw_accounts looks like a true CRM export
    crm_accounts = accounts[
        [
            "account_id",
            "customer_segment",
            "industry_vertical",
            "region",
            "account_manager_id",
            "contract_start_month",
            "contract_term_months",
            "base_discount_pct",
            "initial_service_family",
        ]
    ]

    parquet_opts = {
        "index": False,
        "engine": "pyarrow",
        "coerce_timestamps": "us",
        "allow_truncated_timestamps": True,
    }

    crm_accounts.to_parquet(out_dir / "raw_accounts.parquet", **parquet_opts)
    billing.to_parquet(out_dir / "raw_monthly_billing.parquet", **parquet_opts)
    service_requests.to_parquet(out_dir / "raw_service_requests.parquet", **parquet_opts)

    print(f"[Stage 2 Complete] Output directory: {out_dir}")
    print(f"  - raw_accounts.parquet         : {len(crm_accounts):,} rows")
    print(f"  - raw_monthly_billing.parquet  : {len(billing):,} rows")
    print(f"  - raw_service_requests.parquet : {len(service_requests):,} rows")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic B2B telecom datasets.")
    parser.add_argument("--env", choices=["local", "databricks"], default="local")
    parser.add_argument("--config", default="configs/pipeline_config.yaml")
    args = parser.parse_args()
    run_generator(env=args.env, config_path=args.config)