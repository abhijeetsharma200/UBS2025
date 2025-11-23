import json
import traceback

import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from agent import snitch_agent
from tools import (
    df_trans,
    df_meta,
    get_raw_data_for_ui,
    build_account_dossier,
)


# ==========================================
# PAGE CONFIG & THEME
# ==========================================

st.set_page_config(page_title="Snitch.AI", page_icon="🐀", layout="wide")

st.markdown(
    """
    <style>
    .main {background-color: #0e1117; color: #e0e0e0;}
    h1 {color: #00e676 !important; font-family: monospace;}
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { color: #fff; }
    div[data-testid="stExpander"] details summary p {
        font-weight: bold; color: #ff4b4b; font-size: 1.1em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🐀 Snitch.AI — Client Behavior & Risk Copilot")


# ==========================================
# SHARED VIZ ENGINE
# ==========================================

def viz_network_graph(hub_id, hub_name, specific_targets=None):
    """
    Build a small directed network graph around a hub account,
    or between a specific pair (for loops).
    """
    if specific_targets:
        t1, t2 = specific_targets
        tx = df_trans[
            (
                (df_trans["account_id"] == t1)
                & (df_trans["counterparty_Account_ID"] == t2)
            )
            | (
                (df_trans["account_id"] == t2)
                & (df_trans["counterparty_Account_ID"] == t1)
            )
        ]
        node_color_map = {t1: "#ff0000", t2: "#00e676"}
        title_override = "Circular Loop Detected"
    else:
        tx = df_trans[
            (df_trans["account_id"] == hub_id)
            | (df_trans["counterparty_Account_ID"] == hub_id)
            | (df_trans["ext_counterparty_Account_ID"] == hub_id)
        ].head(100)
        node_color_map = {hub_id: "#ff0000"}
        title_override = f"Network: {hub_name}"

    if tx.empty:
        return None

    G = nx.DiGraph()

    for _, row in tx.iterrows():
        src = str(row["account_id"])
        dst = None
        if "ext_counterparty_Account_ID" in row and isinstance(
            row["ext_counterparty_Account_ID"], str
        ) and row["ext_counterparty_Account_ID"] != "nan":
            dst = str(row["ext_counterparty_Account_ID"])
        elif "counterparty_Account_ID" in row and isinstance(
            row["counterparty_Account_ID"], str
        ) and row["counterparty_Account_ID"] != "nan":
            dst = str(row["counterparty_Account_ID"])

        if dst:
            G.add_node(src, label=src[:5])
            G.add_node(dst, label=dst[:5])
            G.add_edge(src, dst)

    if len(G.nodes) == 0:
        return None

    pos = nx.spring_layout(G, k=0.5, seed=42)

    edge_x, edge_y = [], []
    for edge in G.edges():
        if edge[0] in pos and edge[1] in pos:
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1, color="#555"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for node in G.nodes():
        if node in pos:
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            col = node_color_map.get(node, "#888")
            node_color.append(col)
            node_size.append(20 if col != "#888" else 10)
            node_text.append(str(node))

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_text,
        textposition="top center",
        textfont=dict(color="white", size=10),
        marker=dict(color=node_color, size=node_size, line_width=2),
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title=title_override,
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            showlegend=False,
            height=400,
            margin=dict(l=0, r=0, b=0, t=40),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        ),
    )
    return fig


def render_viz_state(viz_data):
    """
    Render a `viz_data` dict with a list of visuals.
    Each visual has a 'type' (bar_chart, line_chart, network_graph, circular_graph).
    """
    if not viz_data or "visuals" not in viz_data:
        return

    for item in viz_data["visuals"]:
        try:
            st.markdown(f"**{item.get('title', 'Analysis')}**")
            vtype = item["type"]

            if vtype == "bar_chart":
                fig = px.bar(
                    item["data"],
                    x=item["x"],
                    y=item["y"],
                    orientation="h",
                    template="plotly_dark",
                    color=item.get("color"),
                    color_continuous_scale="Redor",
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                )
                st.plotly_chart(fig, use_container_width=True)

            elif vtype == "line_chart":
                fig = px.line(
                    item["data"],
                    x=item["x"],
                    y=item["y"],
                    template="plotly_dark",
                    markers=True,
                )
                fig.update_traces(line_color="#00e676")
                fig.update_layout(
                    height=300, paper_bgcolor="rgba(0,0,0,0)", showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)

            elif vtype == "circular_graph":
                fig = viz_network_graph(
                    None, None, specific_targets=item["target_pair"]
                )
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

            elif vtype == "network_graph":
                fig = viz_network_graph(item["hub_id"], item["hub_name"])
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Could not render chart: {e}")


# ==========================================
# TABS
# ==========================================

tab_chat, tab_search, tab_data = st.tabs(
    ["🕵️‍♂️ Chat Investigator", "📁 Client Dossier", "💾 Raw Data"]
)


# ==========================================
# TAB 1 — CHAT INVESTIGATOR
# ==========================================

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.conversation = snitch_agent.start_conversation()
        st.session_state.messages = []

    # Replay conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if "content" in msg and msg["content"]:
                st.write(msg["content"])
            if "viz_data" in msg and msg["viz_data"]:
                render_viz_state(msg["viz_data"])
            if "plotly_fig" in msg and msg["plotly_fig"]:
                st.plotly_chart(go.Figure(msg["plotly_fig"]), use_container_width=True)

    prompt = st.chat_input(
        "Ask Snitch.AI... (e.g., 'Show a bar chart of the top 5 transactions')"
    )
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                try:
                    st.session_state.conversation.append_user_message(prompt)
                    st.session_state.conversation.execute()

                    all_msgs = st.session_state.conversation.get_messages()
                    final_response = None
                    plotly_fig = None
                    tool_output = None

                    # Walk backward to find tool result and assistant reply
                    for m in reversed(all_msgs):
                        if (
                            hasattr(m, "message_type")
                            and str(m.message_type) == "tool_result"
                        ):
                            if tool_output is None:
                                tool_output = m.content
                        elif hasattr(m, "content") and m.content:
                            final_response = m.content
                            break

                    # Try interpret tool_result as Plotly JSON
                    if tool_output:
                        try:
                            fig_json = json.loads(tool_output)
                            if (
                                isinstance(fig_json, dict)
                                and "data" in fig_json
                                and "layout" in fig_json
                            ):
                                plotly_fig = fig_json
                        except (json.JSONDecodeError, TypeError):
                            pass  # treat as plain text

                    # Fallback: if no LLM content, show tool_output
                    if final_response is None:
                        final_response = (
                            tool_output
                            if tool_output
                            else "I have no new information to report."
                        )

                    st.write(final_response)
                    if plotly_fig:
                        st.plotly_chart(
                            go.Figure(plotly_fig), use_container_width=True
                        )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": final_response,
                            "plotly_fig": plotly_fig,
                            "viz_data": st.session_state.get("latest_viz_data"),
                        }
                    )

                except Exception:
                    st.error(f"An error occurred:\n{traceback.format_exc()}")


# ==========================================
# TAB 2 — CLIENT DOSSIER (HOLISTIC VIEW)
# ==========================================

with tab_search:
    st.header("📁 Generate Client Dossier")

    st.markdown(
        """
        **Describe Client Behavior**  
        Creates a holistic view of the client for monitoring and investigation:
        combines **basic information** (identity, domicile, partner type) with  
        **transactional behavior** (patterns, frequency, anomalies).

        **Answer Specific Questions**  
        Returns concise, data-driven summaries and, when relevant, shows plots
        for **only the risk patterns this account is flagged for**.
        """
    )

    target = st.text_input(
        "Enter Name or Account ID:", placeholder="e.g., Hermine Schäfer or fd2aee70-4b09-4c8b-8aa2-bed00b4b0c83"
    )

    if st.button("Generate Dossier") and target:
        with st.spinner(f"Building dossier for {target}..."):
            st.session_state["latest_viz_data"] = None

            summary_text, viz_data = build_account_dossier(target)

            st.markdown("### 📄 Summary")
            st.write(summary_text)

            st.markdown("### 📊 Risk Visuals")
            if viz_data:
                render_viz_state(viz_data)
            else:
                st.info(
                    "No structuring, mule-like external connectivity, or circular payment "
                    "loops specifically flagged for this account."
                )


# ==========================================
# TAB 3 — RAW DATA INSPECTOR
# ==========================================

with tab_data:
    st.header("💾 Raw Data Inspector")

    if "scan_evidence" in st.session_state:
        title = st.session_state.get("evidence_title", "Latest Scan Evidence")
        with st.expander(f"📂 {title} (Auto-Generated)", expanded=True):
            st.caption(
                "These tables contain the specific records flagged in the chat or dossier analysis."
            )
            evidence_dict = st.session_state["scan_evidence"]
            evidence_tabs = st.tabs(list(evidence_dict.keys()))
            for tab_item, (name, df_ev) in zip(
                evidence_tabs, evidence_dict.items()
            ):
                with tab_item:
                    st.dataframe(df_ev, use_container_width=True)
                    st.caption(f"Count: {len(df_ev)} records")
        st.divider()

    st.subheader("Manual Database Search")
    search_raw = st.text_input(
        "Filter by Name/ID:", placeholder="Enter search term (name or account id)..."
    )

    if search_raw:
        name, tid, meta_row, tx_rows = get_raw_data_for_ui(search_raw)
        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Metadata")
            st.dataframe(meta_row, use_container_width=True)

        with c2:
            st.metric("Total Transactions", len(tx_rows))
            st.metric("Total Volume", f"{tx_rows['Amount'].sum():,.2f}")

        st.subheader(f"Transaction History ({len(tx_rows)}) for {name}")
        st.dataframe(tx_rows, use_container_width=True)
    else:
        st.info("Enter a name or ID above to inspect raw records.")


