"""Dash App for reviewing synthetic transactions."""

from __future__ import annotations

import os
from pathlib import Path

import dash_mantine_components as dmc
import pandas as pd
import plotly.graph_objects as go
import requests
from dash import ALL, Dash, Input, Output, State, callback, ctx, dcc, html

# Fix for enabling react 19 in Dash 4.5
import dash
dash._dash_renderer._set_react_version("19.2.4")

dmc.pre_render_color_scheme()

DATASET_DIR = Path(
    os.environ.get("TRANSACTION_REVIEW_DATASET", "/mnt/data/AML")
)
DATA_PATH = DATASET_DIR / "transactions.csv"
TRANSACTIONS = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()
TRANSACTION_BY_ID = (
    TRANSACTIONS.set_index("transaction_id").to_dict("index")
    if not TRANSACTIONS.empty
    else {}
)


def domino_path_prefix() -> str:
    prefix = os.environ.get("DOMINO_RUN_HOST_PATH", "/")
    return f"/{prefix.strip('/')}/" if prefix.strip("/") else "/"


app = Dash(
    __name__,
    title="Synthetic Transaction Review",
    routes_pathname_prefix="/",
    requests_pathname_prefix=domino_path_prefix(),
)


def review_queue():
    if TRANSACTIONS.empty:
        return dmc.Alert(
            "Run generate_data.py before starting the App.",
            title="Dataset not found",
            color="red",
        )
    rows = []
    queue = TRANSACTIONS.sort_values("amount", ascending=False).head(20)
    for transaction in queue.to_dict("records"):
        transaction_id = transaction["transaction_id"]
        rows.append(
            html.Tr(
                [
                    html.Td(transaction_id),
                    html.Td(f"${transaction['amount']:,.2f}"),
                    html.Td(transaction["channel"].capitalize()),
                    html.Td(
                        dmc.Button(
                            "Review",
                            id={"type": "review-transaction", "index": transaction_id},
                            variant="light",
                            size="compact-sm",
                        )
                    ),
                ]
            )
        )
    return dmc.Table(
        [
            html.Thead(
                html.Tr(
                    [html.Th("Transaction"), html.Th("Amount"), html.Th("Channel"), html.Th("")]
                )
            ),
            html.Tbody(rows),
        ],
        striped=True,
        highlightOnHover=True,
    )


def transaction_volume_figure(color_scheme="light"):
    template = "plotly_dark" if color_scheme == "dark" else "plotly_white"
    if TRANSACTIONS.empty:
        return go.Figure().update_layout(template=template)
    weekly_volume = (
        TRANSACTIONS.assign(
            week=pd.to_datetime(TRANSACTIONS["transaction_date"])
            .dt.to_period("W")
            .dt.start_time
        )
        .groupby("week", as_index=False)["amount"]
        .sum()
    )
    figure = go.Figure(
        go.Scatter(
            x=weekly_volume["week"],
            y=weekly_volume["amount"],
            fill="tozeroy",
            hovertemplate="%{x|%b %d}<br>$%{y:,.0f}<extra></extra>",
        )
    )
    figure.update_layout(
        template=template,
        height=300,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Week",
        yaxis_title="Volume",
    )
    return figure


def endpoint_error() -> str | None:
    missing = [
        name
        # Removed check for Model Access Token
        for name in ("MODEL_ENDPOINT_URL", "MODEL_ACCESS_TOKEN")
        if not os.environ.get(name)
    ]
    return f"Configure these Project variables: {', '.join(missing)}" if missing else None


def endpoint_configuration_alert():
    configuration_error = endpoint_error()
    if not configuration_error:
        return None
    return dmc.Alert(
        configuration_error,
        title="Endpoint unavailable",
        color="red",
    )


@callback(
    Output("transaction-detail", "children"),
    Output("current-transaction", "data"),
    Output("approve-transaction", "disabled"),
    Output("flag-transaction", "disabled"),
    Input({"type": "review-transaction", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def review_transaction(_clicks):
    transaction_id = ctx.triggered_id["index"]
    transaction = TRANSACTION_BY_ID[transaction_id]
    configuration_error = endpoint_error()
    if configuration_error:
        return (
            dmc.Alert(configuration_error, title="Endpoint unavailable", color="red"),
            None,
            True,
            True,
        )
    payload = {
        "transaction_id": transaction_id,
        "amount": transaction["amount"],
        "counterparty_age_days": transaction["counterparty_age_days"],
        "recent_transaction_count": transaction["recent_transaction_count"],
        "recent_aggregate_amount": transaction["recent_aggregate_amount"],
        "channel": transaction["channel"],
    }
    try:
        # Model access tokens are deprecated. Commented out.
        response = requests.post(
            os.environ["MODEL_ENDPOINT_URL"],
            auth=(
                os.environ["MODEL_ACCESS_TOKEN"],
                os.environ["MODEL_ACCESS_TOKEN"],
            ),
            json={"data": payload},
            timeout=15,
        )
        response.raise_for_status()
        result = response.json()["result"]
    except (requests.RequestException, KeyError, ValueError) as e:
        # Flush the error to see what's happening
        print(f"Scoring failed: {e!r}", flush=True)
        return (
            dmc.Alert(
                "The endpoint did not return a score. Check its status and App logs.",
                title="Scoring failed",
                color="red",
            ),
            None,
            True,
            True,
        )
    detail = dmc.Stack(
        [
            dmc.Group(
                [
                    dmc.Title(transaction_id, order=3),
                    dmc.Badge(result["review_priority"], variant="light"),
                ],
                justify="space-between",
            ),
            dmc.Text(f"Risk score: {result['risk_score']:.2f}", fw=700),
            dmc.Text(f"Amount: ${transaction['amount']:,.2f}"),
            dmc.Text("Origin", fw=600),
            dmc.Text(
                f"{transaction['origin_address']} · {transaction['origin_country']}"
            ),
            dmc.Text("Destination", fw=600),
            dmc.Text(
                f"{transaction['destination_address']} · "
                f"{transaction['destination_country']}"
            ),
            dmc.Text("Review indicators", fw=600),
            html.Ul([html.Li(indicator) for indicator in result["review_indicators"]]),
        ],
        gap="sm",
    )
    return detail, transaction_id, False, False


@callback(
    Output("transaction-decision", "children"),
    Output("review-decisions", "data"),
    Input("approve-transaction", "n_clicks"),
    Input("flag-transaction", "n_clicks"),
    Input("current-transaction", "data"),
    State("review-decisions", "data"),
    prevent_initial_call=True,
)
def record_decision(_approve_clicks, _flag_clicks, transaction_id, decisions):
    decisions = decisions or {}
    if not transaction_id:
        return None, decisions
    if ctx.triggered_id == "approve-transaction":
        decisions = {**decisions, transaction_id: "approved"}
    elif ctx.triggered_id == "flag-transaction":
        decisions = {**decisions, transaction_id: "flagged"}
    decision = decisions.get(transaction_id)
    if not decision:
        return None, decisions
    color = "green" if decision == "approved" else "red"
    return dmc.Alert(f"{transaction_id} {decision} for this session.", color=color), decisions


@callback(
    Output("transaction-volume", "figure"),
    Input("color-scheme-toggle", "computedColorScheme"),
)
def update_chart_theme(color_scheme):
    return transaction_volume_figure(color_scheme)


app.layout = dmc.MantineProvider(
    dmc.Container(
        dmc.Stack(
            [
                dcc.Store(id="current-transaction"),
                dcc.Store(id="review-decisions", data={}),
                dmc.Group(
                    [
                        dmc.Title("Synthetic Transaction Review", order=1),
                        dmc.Tooltip(
                            dmc.ColorSchemeToggle(
                                id="color-scheme-toggle",
                                lightIcon="☀",
                                darkIcon="☾",
                                size="lg",
                                **{"aria-label": "Toggle light and dark mode"},
                            ),
                            label="Toggle light and dark mode",
                        ),
                    ],
                    justify="space-between",
                ),
                endpoint_configuration_alert(),
                dmc.Grid(
                    [
                        dmc.GridCol(
                            dmc.Paper(
                                dmc.Stack(
                                    [dmc.Title("Review queue", order=2), review_queue()],
                                    gap="md",
                                ),
                                p="lg",
                                withBorder=True,
                            ),
                            span={"base": 12, "md": 8},
                        ),
                        dmc.GridCol(
                            dmc.Stack(
                                [
                                    dmc.Paper(
                                        dmc.Stack(
                                            [
                                                html.Div(
                                                    "Select Review to score a transaction.",
                                                    id="transaction-detail",
                                                ),
                                                html.Div(id="transaction-decision"),
                                                dmc.Group(
                                                    [
                                                        dmc.Button(
                                                            "Approve",
                                                            id="approve-transaction",
                                                            color="green",
                                                            disabled=True,
                                                        ),
                                                        dmc.Button(
                                                            "Flag",
                                                            id="flag-transaction",
                                                            color="red",
                                                            variant="light",
                                                            disabled=True,
                                                        ),
                                                    ]
                                                ),
                                            ],
                                            gap="md",
                                        ),
                                        p="lg",
                                        withBorder=True,
                                    ),
                                    dmc.Paper(
                                        dmc.Stack(
                                            [
                                                dmc.Title(
                                                    "Transaction volume", order=2
                                                ),
                                                dcc.Graph(
                                                    id="transaction-volume",
                                                    figure=transaction_volume_figure(),
                                                    config={"displayModeBar": False},
                                                ),
                                            ],
                                            gap="sm",
                                        ),
                                        p="lg",
                                        withBorder=True,
                                    ),
                                ],
                                gap="lg",
                            ),
                            span={"base": 12, "md": 4},
                        ),
                    ],
                    gap="lg",
                ),
            ],
            gap="lg",
        ),
        size="xl",
        py="xl",
    )
)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8888, debug=False)
