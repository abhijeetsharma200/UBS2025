import json
import io
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import Annotated, List, Tuple, Optional

import pandas as pd
import streamlit as st
from wayflowcore.tools import tool


# ==========================================
# 1. DATA LOADING
# ==========================================

BASE_PATH = Path("../data_lauzhack")  # adjust if needed


@st.cache_data
def load_data_internal():
    try:
        df_p = pd.read_csv(BASE_PATH / "partner.csv")
        df_pr = pd.read_csv(BASE_PATH / "partner_role.csv")
        df_br = pd.read_csv(BASE_PATH / "business_rel.csv")
        df_bra = pd.read_csv(BASE_PATH / "br_to_account.csv")
        df_a = pd.read_csv(BASE_PATH / "account.csv")
        df_trans = pd.read_csv(BASE_PATH / "transactions_fixed.csv")
        df_pc = pd.read_csv(BASE_PATH / "partner_country.csv")
        df_con = pd.read_csv(BASE_PATH / "client_onboarding_notes.csv")

        # Standardize transaction columns
        df_trans.rename(
            columns={
                "Account ID": "account_id",
                "Debit/Credit": "Transaction_Type",
                "ext_counterparty_Account_ID": "ext_counterparty_Account_ID",
                "counterparty_Account_ID": "counterparty_Account_ID",
            },
            inplace=True,
        )

        df_trans["account_id"] = df_trans["account_id"].astype(str)
        if "ext_counterparty_Account_ID" in df_trans.columns:
            df_trans["ext_counterparty_Account_ID"] = df_trans[
                "ext_counterparty_Account_ID"
            ].astype(str)
        if "counterparty_Account_ID" in df_trans.columns:
            df_trans["counterparty_Account_ID"] = df_trans[
                "counterparty_Account_ID"
            ].astype(str)

        df_trans["Amount"] = pd.to_numeric(
            df_trans["Amount"], errors="coerce"
        ).fillna(0)
        df_trans["Transaction_Type"] = (
            df_trans["Transaction_Type"].astype(str).str.lower().str.strip()
        )
        if "Date" in df_trans.columns:
            df_trans["date_parsed"] = pd.to_datetime(
                df_trans["Date"], errors="coerce"
            )

        # Metadata join (account → partner_name)
        m1 = pd.merge(df_p, df_pr, on="partner_id", how="left")
        m1 = m1[m1["entity_type"] == "BR"]
        m2 = pd.merge(m1, df_br, left_on="entity_id", right_on="br_id", how="left")
        m3 = pd.merge(m2, df_bra, on="br_id", how="left")
        meta = pd.merge(m3, df_a, on="account_id", how="left")[
            ["account_id", "partner_name"]
        ]
        meta["account_id"] = meta["account_id"].astype(str)

        return meta, df_trans, df_p, df_pr, df_br, df_bra, df_a, df_pc, df_con
    except Exception as e:
        st.error(f"Data Load Error: {e}")
        empty = pd.DataFrame()
        return empty, empty, empty, empty, empty, empty, empty, empty, empty


df_meta, df_trans, df_p, df_pr, df_br, df_bra, df_a, df_pc, df_con = load_data_internal()


# ==========================================
# 2. SHARED HELPERS
# ==========================================

def _resolve_target(target: str) -> Tuple[str, str]:
    """
    Try to resolve a free-form input (name or UUID) to an account_id and partner_name.
    """
    clean = str(target).strip()
    # If it's not a UUID-looking thing, treat as name search
    if "-" not in clean and len(clean) < 25:
        match = df_meta[
            df_meta["partner_name"].str.contains(clean, case=False, na=False)
        ]
        if not match.empty:
            return str(match.iloc[0]["account_id"]), match.iloc[0]["partner_name"]
    # Else assume it's an account_id
    row = df_meta[df_meta["account_id"] == clean]
    name = row["partner_name"].iloc[0] if not row.empty else "Unknown"
    return clean, name


def _get_structuring_data() -> pd.DataFrame:
    """All transactions between 9k–10k (structuring window)."""
    return df_trans[(df_trans["Amount"] >= 9000) & (df_trans["Amount"] <= 9999)].copy()


def _get_mule_data() -> pd.DataFrame:
    """Accounts with many unique external counterparties."""
    ext = df_trans.dropna(subset=["ext_counterparty_Account_ID"])
    if ext.empty:
        return pd.DataFrame(columns=["account_id", "Unique_Conns", "partner_name"])
    conns = (
        ext.groupby("account_id")["ext_counterparty_Account_ID"]
        .nunique()
        .reset_index(name="Unique_Conns")
    )
    top = conns.sort_values("Unique_Conns", ascending=False).head(50)
    out = pd.merge(top, df_meta, on="account_id", how="left").fillna("Unknown")
    return out


def _get_loop_data() -> pd.DataFrame:
    """Pairs of accounts sending funds back and forth frequently."""
    internal = df_trans.dropna(subset=["counterparty_Account_ID"])
    if internal.empty:
        return pd.DataFrame(columns=["pair_tuple", "count", "pair_ids"])
    internal = internal[internal["Transaction_Type"] == "debit"].copy()
    internal["pair_tuple"] = internal.apply(
        lambda x: tuple(
            sorted([str(x["account_id"]), str(x["counterparty_Account_ID"])])
        ),
        axis=1,
    )
    top = (
        internal["pair_tuple"]
        .value_counts()
        .head(50)
        .reset_index()
        .rename(columns={"index": "pair_tuple", "pair_tuple": "count"})
    )
    top["pair_ids"] = top["pair_tuple"].astype(str)
    return top


# ---------- Core account summary builder (shared by tools + dossier) ----------

def _build_account_summary_dict(account_id: str) -> dict:
    aid = str(account_id).strip()
    summary = {"account_id": aid}

    # --- Link account → BR → Partner ---
    bra_rows = df_bra[df_bra["account_id"] == aid]
    if bra_rows.empty:
        summary["error"] = "Account not found in br_to_account mapping."
        return summary

    br_ids = bra_rows["br_id"].unique().tolist()
    summary["business_relationship_ids"] = br_ids

    pr_rows = df_pr[(df_pr["entity_type"] == "BR") & (df_pr["entity_id"].isin(br_ids))]
    partner_ids = pr_rows["partner_id"].unique().tolist()
    summary["partner_ids"] = partner_ids

    primary_partner_id = partner_ids[0] if partner_ids else None
    partner_row = None
    if primary_partner_id is not None:
        candidates = df_p[df_p["partner_id"] == primary_partner_id]
        if not candidates.empty:
            partner_row = candidates.iloc[0]

    # --- Client identity & partner type ---
    if partner_row is not None:
        summary["client_name"] = partner_row.get("partner_name", None)
        summary["primary_partner_id"] = primary_partner_id
        partner_class_code = partner_row.get("partner_class_code", None)
        summary["partner_class_code"] = partner_class_code

        pcode = str(partner_class_code).upper() if partner_class_code is not None else ""
        if pcode.startswith("I"):
            partner_type = "Individual"
        elif pcode:
            partner_type = "Corporate"
        else:
            partner_type = "Unknown"
        summary["partner_type"] = partner_type
    else:
        summary["client_name"] = None
        summary["primary_partner_id"] = None
        summary["partner_class_code"] = None
        summary["partner_type"] = "Unknown"

    # --- Domicile ---
    domicile = None
    if primary_partner_id is not None:
        pc_rows = df_pc[df_pc["partner_id"] == primary_partner_id]
        if not pc_rows.empty:
            for col in ["domicile_country", "country_name", "country", "country_code"]:
                if col in pc_rows.columns:
                    domicile = pc_rows.iloc[0][col]
                    break
    summary["domicile"] = domicile

    # --- Number of accounts linked to same client (via BR) ---
    all_accounts_for_br = (
        df_bra[df_bra["br_id"].isin(br_ids)]["account_id"]
        .astype(str)
        .unique()
        .tolist()
    )
    summary["number_of_accounts_for_client"] = len(all_accounts_for_br)
    summary["all_account_ids_for_client"] = all_accounts_for_br

    # --- Main industries (if available on BR) ---
    industries = None
    br_rows = df_br[df_br["br_id"].isin(br_ids)]
    for col in ["industry_name", "industry", "sector_name", "sector"]:
        if col in br_rows.columns and not br_rows[col].isna().all():
            industries = br_rows[col].value_counts().head(3).index.tolist()
            break
    summary["main_industries"] = industries

    # --- Transaction behavior ---
    tx = df_trans[df_trans["account_id"] == aid].copy()
    if tx.empty:
        summary["transaction_behavior"] = {
            "note": "No transactions found for this account."
        }
        summary["cross_border_exposure"] = None
        return summary

    total_txs = len(tx)
    inflow = tx.loc[
        tx["Transaction_Type"].str.contains("credit", case=False, na=False), "Amount"
    ].sum()
    outflow = tx.loc[
        tx["Transaction_Type"].str.contains("debit", case=False, na=False), "Amount"
    ].sum()
    avg_amount = tx["Amount"].mean()
    largest_tx = tx["Amount"].max()
    smallest_tx = tx["Amount"].min()

    summary["transaction_behavior"] = {
        "total_transactions": int(total_txs),
        "total_inflow": float(inflow),
        "total_outflow": float(outflow),
        "net_flow": float(inflow - outflow),
        "average_amount": float(avg_amount),
        "largest_amount": float(largest_tx),
        "smallest_amount": float(smallest_tx),
    }

    # --- Cross-border exposure (if we have domicile + tx-country column) ---
    cross_border_stats = None
    tx_country_col = None
    for col in ["Country", "country", "booking_country", "counterparty_country"]:
        if col in tx.columns:
            tx_country_col = col
            break

    if domicile is not None and tx_country_col is not None:
        is_cross = tx[tx[tx_country_col] != domicile]
        cross_border_stats = {
            "number_of_cross_border_txs": int(len(is_cross)),
            "share_of_cross_border_txs": float(len(is_cross) / total_txs)
            if total_txs > 0
            else 0.0,
            "cross_border_volume": float(is_cross["Amount"].sum()),
        }

    summary["cross_border_exposure"] = cross_border_stats
    return summary


# ==========================================
# 3. PRE-BUILT RISK SCAN TOOLS
# ==========================================

@tool(description_mode="only_docstring")
def detect_structuring() -> str:
    """
    Detect transactions just below the reporting threshold (Smurfing / Structuring).
    Flags 9k–10k flows and sets evidence + plots in the Streamlit session.
    """
    struct = _get_structuring_data()
    if struct.empty:
        return "No structuring detected in the 9k–10k range."

    st.session_state["scan_evidence"] = {"📉 Structuring Events": struct}
    st.session_state["evidence_title"] = "Structuring / Smurfing Analysis"

    top_s = struct["account_id"].value_counts().head(5)
    text_list = []
    for acc_id, count in top_s.items():
        nm_row = df_meta[df_meta["account_id"] == str(acc_id)]
        nm = nm_row["partner_name"].iloc[0] if not nm_row.empty else "Unknown"
        text_list.append(f"- **{nm}** ({count} txs)")

    agg = struct["account_id"].value_counts().head(10).reset_index()
    agg.columns = ["account_id", "count"]
    agg = pd.merge(agg, df_meta, on="account_id", how="left").fillna("Unknown")

    st.session_state["latest_viz_data"] = {
        "visuals": [
            {
                "type": "bar_chart",
                "title": "🚨 Top Structuring Suspects (9k–10k)",
                "data": agg,
                "x": "count",
                "y": "partner_name",
                "color": "count",
            }
        ]
    }

    return (
        f"**Structuring Report**\nFound {len(struct)} suspicious transactions.\n"
        + "**Top Offenders:**\n"
        + "\n".join(text_list)
    )


@tool(description_mode="only_docstring")
def detect_money_mules() -> str:
    """
    Detect potential money-mule accounts with many unique external counterparties.
    """
    mules = _get_mule_data()
    if mules.empty:
        return "No money mule patterns detected."

    st.session_state["scan_evidence"] = {"🚩 Potential Mules": mules}
    st.session_state["evidence_title"] = "Money Mule Investigation"

    top_mule = mules.iloc[0]
    st.session_state["latest_viz_data"] = {
        "visuals": [
            {
                "type": "network_graph",
                "title": f"🕸️ Primary Mule Hub: {top_mule['partner_name']}",
                "hub_id": str(top_mule["account_id"]),
                "hub_name": top_mule["partner_name"],
            }
        ]
    }

    return (
        f"**Mule Report**\nTop Suspect: **{top_mule['partner_name']}** with "
        f"{top_mule['Unique_Conns']} unique external connections."
    )


@tool(description_mode="only_docstring")
def detect_circular_payments() -> str:
    """
    Detect circular payment loops between pairs of internal accounts (round tripping).
    """
    loops = _get_loop_data()
    if loops.empty:
        return "No circular payment loops found."

    st.session_state["scan_evidence"] = {"🔄 Round Trip Pairs": loops[["pair_ids", "count"]]}
    st.session_state["evidence_title"] = "Circular Payment Analysis"

    top_pair = loops.iloc[0]["pair_tuple"]
    st.session_state["latest_viz_data"] = {
        "visuals": [
            {
                "type": "circular_graph",
                "title": "🔄 Highest Frequency Loop",
                "target_pair": list(top_pair),
            }
        ]
    }

    return (
        f"**Circular Payment Report**\nFound {len(loops)} pairs cycling funds.\n"
        f"Top Loop: IDs {loops.iloc[0]['pair_ids']} repeated {loops.iloc[0]['count']} times."
    )


@tool(description_mode="only_docstring")
def scan_network_for_risks() -> str:
    """
    MASTER SCAN: run Structuring, Money Mule, and Circular Loop checks on the full network.
    Populates session evidence and combined visuals.
    """
    struct = _get_structuring_data()
    mules = _get_mule_data()
    loops = _get_loop_data()

    st.session_state["scan_evidence"] = {
        "🚩 Mules": mules,
        "📉 Structuring": struct,
        "🔄 Loops": loops[["pair_ids", "count"]] if not loops.empty else loops,
    }
    st.session_state["evidence_title"] = "Full Network Diagnostic"

    viz_list = []
    if not struct.empty:
        agg = struct["account_id"].value_counts().head(5).reset_index()
        agg.columns = ["account_id", "count"]
        agg = pd.merge(agg, df_meta, on="account_id", how="left").fillna("Unknown")
        viz_list.append(
            {
                "type": "bar_chart",
                "title": "🚨 Structuring",
                "data": agg,
                "x": "count",
                "y": "partner_name",
                "color": "count",
            }
        )
    if not mules.empty:
        viz_list.append(
            {
                "type": "network_graph",
                "title": "🕸️ Top Mule Hub",
                "hub_id": str(mules.iloc[0]["account_id"]),
                "hub_name": mules.iloc[0]["partner_name"],
            }
        )

    st.session_state["latest_viz_data"] = {"visuals": viz_list}

    return (
        "**Full Scan Complete**\n"
        f"- Mules: {len(mules)} found (Top: {mules.iloc[0]['partner_name'] if not mules.empty else 'N/A'})\n"
        f"- Structuring: {len(struct)} txs found.\n"
        f"- Loops: {len(loops)} pairs found."
    )


@tool(description_mode="only_docstring")
def analyze_account_profile(target: Annotated[str, "Name or Account ID"]) -> str:
    """
    Deep dive into one specific account: loads its timeline + network plot in the UI
    and returns a short textual profile pointer to the Raw Data tab.
    """
    tid, tname = _resolve_target(target)
    tx = df_trans[df_trans["account_id"] == tid].copy()
    if tx.empty:
        return f"No data for {tname}."

    st.session_state["scan_evidence"] = {"📄 Transaction History": tx}
    st.session_state["evidence_title"] = f"Dossier: {tname}"

    monthly = pd.DataFrame()
    if "date_parsed" in tx.columns:
        monthly = (
            tx.groupby(tx["date_parsed"].dt.to_period("M"))
            .size()
            .reset_index(name="count")
        )
        monthly["month"] = monthly["date_parsed"].astype(str)

    st.session_state["latest_viz_data"] = {
        "visuals": [
            {
                "type": "line_chart",
                "title": f"Timeline: {tname}",
                "data": monthly,
                "x": "month",
                "y": "count",
            },
            {
                "type": "network_graph",
                "title": f"Network: {tname}",
                "hub_id": tid,
                "hub_name": tname,
            },
        ]
    }

    return f"**Profile for {tname}**\nStats loaded. Check Raw Data tab for full history."


@tool(description_mode="only_docstring")
def get_account_summary(
    account_id: Annotated[str, "Account ID"]
) -> str:
    """
    Given an account_id, return a JSON-serializable summary including:
    client identity, domicile, partner type, number of accounts, main industries,
    transaction behavior overview, and cross-border exposure.
    """
    try:
        summary = _build_account_summary_dict(account_id)
        return json.dumps(summary, indent=4, default=str)
    except Exception as e:
        return json.dumps(
            {"account_id": account_id, "error": str(e)}, indent=4, default=str
        )


@tool(description_mode="only_docstring")
def execute_python_code(
    code: Annotated[str, "Python code to execute over df_trans, df_meta, etc."]
) -> str:
    """
    Execute arbitrary Python for data questions.
    - Access to pandas as `pd` and dataframes: df_trans, df_meta, df_p, df_pr,
      df_br, df_bra, df_a, df_pc, df_con.
    - For Plotly charts: build a dict with 'data' and 'layout' and print
      `json.dumps(fig_dict)`. The UI will render it.
    Returns the printed text or JSON string.
    """
    local_scope = {
        "pd": pd,
        "df_trans": df_trans,
        "df_meta": df_meta,
        "df_p": df_p,
        "df_pr": df_pr,
        "df_br": df_br,
        "df_bra": df_bra,
        "df_a": df_a,
        "df_pc": df_pc,
        "df_con": df_con,
        "json": json,
    }
    try:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exec(code, local_scope)
        result = buffer.getvalue()
        return result if result else "Code executed successfully with no output."
    except Exception:
        return f"An error occurred:\n{traceback.format_exc()}"


# ==========================================
# 4. DOSSIER HELPER FOR TAB 2 (NOT A TOOL)
# ==========================================

def build_account_dossier(target: str):
    """
    Build a short textual summary + viz_data for a single account.
    - Uses _build_account_summary_dict
    - Checks whether the account is involved in structuring / mule / loops
      and creates visuals only for the patterns it is actually flagged for.
    Returns: (summary_markdown: str, viz_data: dict or None)
    """
    tid, tname = _resolve_target(target)
    summary_dict = _build_account_summary_dict(tid)

    if "error" in summary_dict:
        return f"No profile available for {tid}: {summary_dict['error']}", None

    # --- Text summary ---
    tb = summary_dict.get("transaction_behavior", {}) or {}
    cb = summary_dict.get("cross_border_exposure", {}) or {}

    lines = []
    lines.append(f"**Client:** {summary_dict.get('client_name', 'Unknown')}  ")
    lines.append(f"**Account ID:** `{tid}`  ")
    lines.append(
        f"**Partner Type:** {summary_dict.get('partner_type', 'Unknown')} "
        f"(class code: {summary_dict.get('partner_class_code', 'N/A')})  "
    )
    lines.append(f"**Domicile:** {summary_dict.get('domicile', 'Unknown')}  ")
    lines.append(
        f"**Number of Accounts (same client):** {summary_dict.get('number_of_accounts_for_client', 0)}  "
    )

    if "total_transactions" in tb:
        lines.append(
            f"**Transactions:** {tb['total_transactions']} "
            f"(net flow {tb.get('net_flow', 0):,.2f})  "
        )
        lines.append(
            f"**Average Amount:** {tb.get('average_amount', 0):,.2f} "
            f"(largest {tb.get('largest_amount', 0):,.2f})  "
        )

    if cb:
        share = cb.get("share_of_cross_border_txs", 0.0)
        lines.append(
            f"**Cross-Border Exposure:** "
            f"{cb.get('number_of_cross_border_txs', 0)} txs "
            f"({share:.1%} of all), volume {cb.get('cross_border_volume', 0):,.2f}  "
        )

    industries = summary_dict.get("main_industries")
    if industries:
        lines.append(f"**Main Industries:** {', '.join(map(str, industries))}  ")

    # --- Flag patterns and build visuals ---
    visuals = []
    evidence = {}

    # 1) Structuring for this account
    struct_all = _get_structuring_data()
    struct_acc = struct_all[struct_all["account_id"] == tid]
    if not struct_acc.empty:
        evidence["📉 Structuring Events (Account)"] = struct_acc
        agg_s = (
            struct_acc.groupby(struct_acc["date_parsed"].dt.date)["Amount"]
            .sum()
            .reset_index(name="total_amount")
            if "date_parsed" in struct_acc.columns
            else struct_acc[["Amount"]]
        )
        if "date_parsed" in struct_acc.columns:
            visuals.append(
                {
                    "type": "line_chart",
                    "title": "Structuring Pattern (9k–10k)",
                    "data": agg_s.rename(columns={"date_parsed": "date"}),
                    "x": "date",
                    "y": "total_amount",
                }
            )
        else:
            visuals.append(
                {
                    "type": "bar_chart",
                    "title": "Structuring Pattern (9k–10k)",
                    "data": struct_acc,
                    "x": "Amount",
                    "y": "account_id",
                    "color": "Amount",
                }
            )
        lines.append("🚨 **Flagged for structuring (9k–10k transactions).**")

    # 2) Mule-style connectivity for this account
    ext = df_trans.dropna(subset=["ext_counterparty_Account_ID"])
    if not ext.empty:
        conns = (
            ext.groupby("account_id")["ext_counterparty_Account_ID"]
            .nunique()
            .reset_index(name="Unique_Conns")
        )
        row = conns[conns["account_id"] == tid]
        if not row.empty:
            unique_conns = int(row["Unique_Conns"].iloc[0])
            # Threshold can be tuned; 15 is a proxy "high"
            if unique_conns >= 15:
                lines.append(
                    f"🚩 **High external connectivity:** {unique_conns} unique external counterparties."
                )
                visuals.append(
                    {
                        "type": "network_graph",
                        "title": "External Network (Potential Mule Pattern)",
                        "hub_id": tid,
                        "hub_name": tname,
                    }
                )

    # 3) Circular loops involving this account
    loops = _get_loop_data()
    if not loops.empty:
        mask = loops["pair_tuple"].apply(lambda tup: tid in tup)
        loops_acc = loops[mask]
        if not loops_acc.empty:
            first_pair = list(loops_acc.iloc[0]["pair_tuple"])
            visuals.append(
                {
                    "type": "circular_graph",
                    "title": "Circular Payment Loop Involving This Account",
                    "target_pair": first_pair,
                }
            )
            lines.append("🔄 **Involved in circular payment loop(s).**")
            evidence["🔄 Loops (Account)"] = loops_acc[["pair_ids", "count"]]

    # Store evidence for Raw Data tab
    if evidence:
        st.session_state["scan_evidence"] = evidence
        st.session_state["evidence_title"] = f"Dossier Evidence: {tname}"

    viz_data = {"visuals": visuals} if visuals else None
    return "\n".join(lines), viz_data


# ==========================================
# 5. UI HELPER: RAW DATA
# ==========================================

def get_raw_data_for_ui(target_input: str):
    """
    Helper for the Raw Data tab: resolve a target and return
    (name, account_id, meta_row_df, tx_rows_df).
    """
    tid, tname = _resolve_target(target_input)
    meta_row = df_meta[df_meta["account_id"] == tid]
    tx_rows = df_trans[df_trans["account_id"] == tid]
    return tname, tid, meta_row, tx_rows


# ==========================================
# 6. TOOL EXPORT
# ==========================================

ALL_TOOLS: List = [
    scan_network_for_risks,
    detect_structuring,
    detect_money_mules,
    detect_circular_payments,
    analyze_account_profile,
    get_account_summary,
    execute_python_code,
]

