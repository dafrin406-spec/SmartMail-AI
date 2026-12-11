"""Interactive Plotly visualization helpers for SmartMail AI."""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go

_BG_PAPER = "rgba(0,0,0,0)"
_BG_PLOT = "rgba(10, 17, 40, 0.45)"
_GRID_COLOR = "rgba(56, 189, 248, 0.12)"
_TEXT_COLOR = "#E2E8F0"
_MUTED_COLOR = "#94A3B8"

_MODEL_COLORS = {
    "Multinomial Naive Bayes": "#38BDF8",
    "Logistic Regression": "#818CF8",
    "Random Forest": "#A855F7",
    "LinearSVC": "#22D3EE",
}


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent midnight-navy glassmorphic styling to Plotly charts."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=16, color="#F8FAFC", family="Inter, Segoe UI, sans-serif"),
            x=0.02,
        ),
        paper_bgcolor=_BG_PAPER,
        plot_bgcolor=_BG_PLOT,
        font=dict(color=_TEXT_COLOR, family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=48, r=24, t=54, b=46),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.65)",
            bordercolor="rgba(56, 189, 248, 0.25)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR)
    fig.update_yaxes(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR)
    return fig


def plot_metric_comparison(
    ranked_models: List[Dict[str, Any]],
    metric_key: str,
    title: str,
    best_model_name: str = "",
) -> go.Figure:
    """Bar chart comparing all four models on a single metric."""
    names = [m["model_name"] for m in ranked_models]
    values = [float(m.get(metric_key, 0.0) or 0.0) * 100.0 for m in ranked_models]
    colors = [
        "#22D3EE" if name == best_model_name else "#4F46E5"
        for name in names
    ]
    borders = [
        "#67E8F9" if name == best_model_name else "#818CF8"
        for name in names
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=values,
                text=[f"{v:.2f}%" for v in values],
                textposition="outside",
                marker=dict(color=colors, line=dict(color=borders, width=1.5)),
                hovertemplate="<b>%{x}</b><br>" + title + ": %{y:.2f}%<extra></extra>",
            )
        ]
    )
    min_y = max(0.0, min(values) - 8.0) if values else 0.0
    fig.update_yaxes(range=[min_y, 104], title_text="Score (%)")
    return _apply_dark_layout(fig, title, height=340)


def plot_all_metrics_grouped(ranked_models: List[Dict[str, Any]]) -> go.Figure:
    """Grouped bar chart of Accuracy, Precision, Recall, and F1-score."""
    names = [m["model_name"] for m in ranked_models]
    metric_defs = [
        ("accuracy", "Accuracy", "#38BDF8"),
        ("precision", "Precision", "#22C55E"),
        ("recall", "Recall", "#A855F7"),
        ("f1_score", "F1-Score", "#F59E0B"),
    ]
    fig = go.Figure()
    for key, label, color in metric_defs:
        vals = [float(m.get(key, 0.0) or 0.0) * 100.0 for m in ranked_models]
        fig.add_trace(
            go.Bar(
                name=label,
                x=names,
                y=vals,
                text=[f"{v:.1f}%" for v in vals],
                textposition="auto",
                marker_color=color,
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[70, 103], title_text="Percentage (%)")
    return _apply_dark_layout(fig, "All-Metric Performance Comparison", height=420)


def plot_confusion_matrix(cm_dict: Dict[str, Any], model_name: str) -> go.Figure:
    """Interactive confusion matrix heatmap with clear FP/FN annotations."""
    tn = cm_dict["tn"]
    fp = cm_dict["fp"]
    fn = cm_dict["fn"]
    tp = cm_dict["tp"]

    z = [[tn, fp], [fn, tp]]
    annotations = [
        [f"TN: {tn}<br>(Legit ✓)", f"FP: {fp}<br>(False Alarm)"],
        [f"FN: {fn}<br>(Missed Spam)", f"TP: {tp}<br>(Spam Caught ✓)"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: NOT SPAM", "Predicted: SPAM"],
            y=["Actual: NOT SPAM", "Actual: SPAM"],
            text=annotations,
            texttemplate="%{text}",
            textfont=dict(size=13, color="#FFFFFF"),
            colorscale=[
                [0.0, "#0F172A"],
                [0.35, "#1E3A8A"],
                [0.7, "#0284C7"],
                [1.0, "#22D3EE"],
            ],
            showscale=False,
            hovertemplate="%{y} | %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_dark_layout(fig, f"Confusion Matrix — {model_name}", height=340)


def plot_class_distribution(
    spam_count: int,
    ham_count: int,
    title: str = "Email Class Distribution",
) -> go.Figure:
    """Donut chart showing Spam vs Legitimate class counts."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Legitimate (NOT SPAM)", "Spam (SPAM)"],
                values=[ham_count, spam_count],
                hole=0.58,
                marker=dict(
                    colors=["#10B981", "#EF4444"],
                    line=dict(color="#050B1E", width=2),
                ),
                textinfo="label+percent+value",
                textfont=dict(color="#F8FAFC", size=12),
                hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    return _apply_dark_layout(fig, title, height=360)


def plot_subset_breakdown(subset_counts: Dict[str, int]) -> go.Figure:
    """Horizontal bar chart showing SpamAssassin corpus subsets."""
    ordered = sorted(subset_counts.items(), key=lambda kv: kv[1], reverse=False)
    labels = [k for k, _ in ordered]
    vals = [v for _, v in ordered]
    colors = ["#EF4444" if "spam" in lbl else "#10B981" for lbl in labels]

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=vals,
                orientation="h",
                text=[f"{v:,}" for v in vals],
                textposition="outside",
                marker_color=colors,
            )
        ]
    )
    fig.update_xaxes(title_text="Deduplicated Emails")
    return _apply_dark_layout(fig, "Corpus Subset Composition", height=360)


def plot_top_terms(
    terms: List[Dict[str, Any]],
    title: str,
    color: str = "#38BDF8",
) -> go.Figure:
    """Horizontal bar chart of top weighted/important terms."""
    if not terms:
        return _apply_dark_layout(go.Figure(), title, height=340)

    ordered = list(reversed(terms[:15]))
    labels = [item["term"] for item in ordered]
    weights = [abs(float(item["weight"])) for item in ordered]

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=weights,
                orientation="h",
                text=[f"{w:.3f}" for w in weights],
                textposition="outside",
                marker_color=color,
            )
        ]
    )
    fig.update_xaxes(title_text="Magnitude")
    return _apply_dark_layout(fig, title, height=430)


def plot_feature_contributions(
    spam_drivers: List[Dict[str, Any]],
    legitimate_drivers: List[Dict[str, Any]],
) -> go.Figure:
    """Diverging bar chart explaining positive (SPAM) vs negative (NOT SPAM) features."""
    items: List[tuple[str, float, str]] = []
    for d in spam_drivers[:6]:
        items.append((d["term"], float(d["contribution"]), "#EF4444"))
    for d in legitimate_drivers[:6]:
        items.append((d["term"], float(d["contribution"]), "#10B981"))

    if not items:
        return _apply_dark_layout(go.Figure(), "Feature Contribution Breakdown", height=300)

    items.sort(key=lambda x: x[1])
    terms = [it[0] for it in items]
    contribs = [it[1] for it in items]
    colors = [it[2] for it in items]

    fig = go.Figure(
        data=[
            go.Bar(
                y=terms,
                x=contribs,
                orientation="h",
                marker_color=colors,
                text=[f"{c:+.3f}" for c in contribs],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.4f}<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(title_text="← Legitimate (NOT SPAM)   |   SPAM →")
    return _apply_dark_layout(
        fig, "Per-Email Feature Contribution Breakdown", height=max(300, 34 * len(items) + 100)
    )
