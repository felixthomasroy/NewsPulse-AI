
import os
import html
from textwrap import dedent

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from predict import SentimentPredictor
from news_api import fetch_news


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NewsPulse AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

COLORS = {
    "Positive": "#16A34A",
    "Negative": "#DC2626",
    "Neutral": "#64748B"
}

BACKGROUNDS = {
    "Positive": "#DCFCE7",
    "Negative": "#FEE2E2",
    "Neutral": "#F1F5F9"
}

SENTIMENTS = ["Positive", "Negative", "Neutral"]

BLUE = "#2563EB"


# ==========================================
# SAFE HTML RENDERING
# ==========================================

def render_html(content):
    st.html(dedent(content).strip())


def safe(value):
    return html.escape(str(value))


# ==========================================
# LIGHT THEME STYLING
# ==========================================

render_html("""
<style>

.stApp {
    background: #F5F7FB;
    color: #172033;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stHeader"] {
    background: #F5F7FB;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

h1, h2, h3, h4 {
    color: #172033 !important;
    letter-spacing: -0.6px;
}

.brand {
    font-size: 27px;
    font-weight: 800;
    color: #2563EB;
    letter-spacing: -1px;
    margin-bottom: 12px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 20px;
    min-height: 115px;
    box-shadow: 0 3px 12px rgba(15,23,42,0.04);
}

.metric-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    font-size: 32px;
    font-weight: 750;
    margin-top: 8px;
    letter-spacing: -1px;
    overflow-wrap: anywhere;
}

.metric-subtitle {
    font-size: 12px;
    color: #64748B;
    margin-top: 5px;
}

.analytics-heading {
    background: #EFF6FF;
    border: 1px solid #DBEAFE;
    border-left: 4px solid #2563EB;
    padding: 18px 20px;
    border-radius: 10px;
    color: #1E40AF;
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 15px;
}

.st-key-analytics_panel {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 5px 25px rgba(15,23,42,0.04);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
}

.news-title {
    color: #172033;
    font-size: 18px;
    font-weight: 650;
    line-height: 1.5;
    margin: 10px 0;
}

.news-description {
    color: #64748B;
    font-size: 13px;
    line-height: 1.7;
    margin-bottom: 12px;
}

.news-meta {
    color: #64748B;
    font-size: 12px;
    margin-bottom: 10px;
}

.sentiment-pill {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 650;
}

.progress-track {
    background: #E2E8F0;
    height: 7px;
    border-radius: 20px;
    overflow: hidden;
    margin: 7px 0 12px;
}

.progress-fill {
    height: 100%;
    border-radius: 20px;
}

[data-baseweb="tab-list"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 6px;
    border-radius: 12px;
    gap: 8px;
}

[data-baseweb="tab"] {
    border-radius: 8px;
    padding: 12px 24px;
    font-weight: 600;
    color: #64748B;
}

[aria-selected="true"][data-baseweb="tab"] {
    background: #EFF6FF;
    color: #2563EB;
}

[data-baseweb="tab-highlight"] {
    background: #2563EB;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button[kind="primary"] {
    background: #2563EB;
    color: #FFFFFF;
    border: none;
}

.stButton > button[kind="primary"]:hover {
    background: #1D4ED8;
    color: #FFFFFF;
}

.stDownloadButton > button {
    border-radius: 9px;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 16px;
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 20px;
    margin-top: 25px;
    border-top: 1px solid #E2E8F0;
}

</style>
""")


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_predictor():
    return SentimentPredictor()


try:
    predictor = load_predictor()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.info("Run python train.py first.")
    st.stop()


# ==========================================
# UI COMPONENTS
# ==========================================

def metric_card(label, value, color, subtitle=""):

    render_html(f"""
    <div class="metric-card">
        <div class="metric-label">
            {safe(label)}
        </div>
        <div class="metric-value" style="color:{color};">
            {safe(value)}
        </div>
        <div class="metric-subtitle">
            {safe(subtitle)}
        </div>
    </div>
    """)


def sentiment_badge(sentiment):

    color = COLORS.get(sentiment, "#64748B")
    background = BACKGROUNDS.get(
        sentiment, "#F1F5F9"
    )

    render_html(f"""
    <span class="sentiment-pill"
          style="color:{color};background:{background};">
        {safe(sentiment)}
    </span>
    """)


def confidence_bar(value, color, label="Confidence"):

    value = max(0, min(100, float(value)))

    render_html(f"""
    <div style="
        display:flex;
        justify-content:space-between;
        font-size:12px;
        color:#64748B;
    ">
        <span>{safe(label)}</span>
        <strong style="color:{color};">
            {value:.1f}%
        </strong>
    </div>

    <div class="progress-track">
        <div class="progress-fill"
             style="width:{value}%;background:{color};">
        </div>
    </div>
    """)


def style_chart(fig, height=340):

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        font=dict(
            family="Arial",
            color="#475569",
            size=12
        ),
        title_font=dict(
            size=16,
            color="#172033"
        ),
        margin=dict(
            l=20,
            r=20,
            t=55,
            b=45
        ),
        legend=dict(
            orientation="h",
            y=-0.2
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font_color="#172033"
        )
    )

    fig.update_xaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#E2E8F0"
    )

    fig.update_yaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#E2E8F0"
    )

    return fig


def show_chart(fig, height=340, key=None):

    st.plotly_chart(
        style_chart(fig, height),
        use_container_width=True,
        theme=None,
        key=key,
        config={
            "displayModeBar": False
        }
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    render_html("""
    <div class="brand">◈ NewsPulse AI</div>
    """)

    st.caption("🟢 Model ready")

    st.divider()

    st.markdown("### News settings")

    countries = {
        "All Countries": "",
        "India": "in",
        "United States": "us",
        "United Kingdom": "gb",
        "Australia": "au",
        "Canada": "ca"
    }

    country = st.selectbox(
        "Country",
        list(countries.keys()),
        index=1
    )

    categories = {
        "All Categories": "",
        "Business": "business",
        "Technology": "technology",
        "Sports": "sports",
        "Politics": "politics",
        "Health": "health",
        "Science": "science",
        "Entertainment": "entertainment",
        "World": "world"
    }

    category = st.selectbox(
        "Category",
        list(categories.keys())
    )

    keyword = st.text_input(
        "Search",
        placeholder="AI, football, economy..."
    )

    pages = st.slider(
        "API pages",
        min_value=1,
        max_value=5,
        value=2
    )

    fetch_button = st.button(
        "Fetch & Analyze",
        type="primary",
        use_container_width=True
    )

    st.divider()

    if st.button(
        "Clear results",
        use_container_width=True
    ):

        for key in [
            "news",
            "query",
            "updated_at",
            "sentiment_filter",
            "source_filter",
            "date_filter",
            "article_page"
        ]:
            st.session_state.pop(key, None)

        st.rerun()

    st.caption("NewsData.io · BiLSTM")


# ==========================================
# MAIN HEADER
# ==========================================

st.title("NewsPulse AI")
st.caption("News sentiment analysis")


# ==========================================
# FETCH AND ANALYZE NEWS
# ==========================================

if fetch_button:

    try:

        with st.spinner("Analyzing news..."):

            articles = fetch_news(
                country=countries[country],
                category=categories[category],
                keyword=keyword,
                pages=pages
            )

            if articles:

                df = pd.DataFrame(articles)

                df = df.drop_duplicates(
                    subset=["headline"]
                ).reset_index(drop=True)

                for column in [
                    "description",
                    "source",
                    "date",
                    "url",
                    "image"
                ]:

                    if column not in df.columns:
                        df[column] = ""

                df["source"] = (
                    df["source"]
                    .fillna("Unknown")
                    .replace("", "Unknown")
                    .astype(str)
                )

                df["description"] = (
                    df["description"]
                    .fillna("")
                    .astype(str)
                )

                predictions = predictor.predict_batch(
                    df["headline"].tolist()
                )

                df["sentiment"] = [
                    p["sentiment"]
                    for p in predictions
                ]

                df["confidence"] = [
                    p["confidence"]
                    for p in predictions
                ]

                df["reliable"] = [
                    bool(
                        p.get(
                            "reliable",
                            p["confidence"] >= 60
                        )
                    )
                    for p in predictions
                ]

                df["status"] = [
                    p.get(
                        "status",
                        "Higher confidence"
                        if p["confidence"] >= 60
                        else "Low confidence"
                    )
                    for p in predictions
                ]

                df["date"] = pd.to_datetime(
                    df["date"],
                    errors="coerce",
                    utc=True
                )

                st.session_state["news"] = df

                st.session_state["query"] = (
                    f"{country} · {category} · "
                    f"{keyword or 'All topics'}"
                )

                st.session_state["updated_at"] = (
                    pd.Timestamp.now()
                    .strftime("%d %b, %I:%M %p")
                )

                for key in [
                    "sentiment_filter",
                    "source_filter",
                    "date_filter",
                    "article_page"
                ]:
                    st.session_state.pop(key, None)

                st.toast(
                    f"{len(df)} articles analyzed"
                )

            else:

                st.session_state.pop("news", None)
                st.warning("No articles found.")

    except Exception as e:

        st.error(f"Unable to fetch news: {e}")


# ==========================================
# NEWS FILTERS
# ==========================================

filtered = pd.DataFrame()

if "news" in st.session_state:

    df = st.session_state["news"].copy()

    st.caption(
        st.session_state.get("query", "")
        + " | Updated: "
        + st.session_state.get("updated_at", "")
    )

    with st.expander("Filters"):

        f1, f2, f3 = st.columns(3)

        with f1:

            sentiments = st.multiselect(
                "Sentiment",
                SENTIMENTS,
                default=SENTIMENTS,
                key="sentiment_filter"
            )

        with f2:

            sources = sorted(
                df["source"].unique().tolist()
            )

            selected_sources = st.multiselect(
                "Source",
                sources,
                default=sources,
                key="source_filter"
            )

        with f3:

            min_confidence = st.slider(
                "Minimum confidence (%)",
                0,
                100,
                0
            )

        filtered = df[
            df["sentiment"].isin(sentiments)
            & df["source"].isin(selected_sources)
            & (df["confidence"] >= min_confidence)
        ].copy()

        valid_dates = df["date"].dropna()

        if not valid_dates.empty:

            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()

            date_range = st.date_input(
                "Publication date (UTC)",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="date_filter"
            )

            if isinstance(
                date_range, (tuple, list)
            ) and len(date_range) == 2:

                start = pd.Timestamp(
                    date_range[0],
                    tz="UTC"
                )

                end = pd.Timestamp(
                    date_range[1],
                    tz="UTC"
                ) + pd.Timedelta(days=1)

                date_mask = (
                    (filtered["date"] >= start)
                    & (filtered["date"] < end)
                )

                # Keep unknown dates when the
                # complete date range is selected.

                if (
                    date_range[0] == min_date
                    and date_range[1] == max_date
                ):

                    date_mask = (
                        date_mask
                        | filtered["date"].isna()
                    )

                filtered = filtered[date_mask]

        if st.checkbox("Hide uncertain predictions"):

            filtered = filtered[
                filtered["reliable"]
            ]


# ==========================================
# NAVIGATION TABS
# ==========================================

overview_tab, analytics_tab, predict_tab, model_tab = st.tabs([
    "Overview",
    "Analytics",
    "Predict",
    "Model"
])


# ==========================================
# OVERVIEW TAB
# ==========================================

with overview_tab:

    if filtered.empty:

        with st.container(border=True):

            if "news" in st.session_state:

                st.info("No articles match your filters.")

            else:

                st.info("Fetch news using the sidebar.")

    else:

        total = len(filtered)

        counts = (
            filtered["sentiment"]
            .value_counts()
            .reindex(SENTIMENTS, fill_value=0)
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            metric_card(
                "Total articles",
                total,
                BLUE
            )

        with c2:

            metric_card(
                "Positive",
                counts["Positive"],
                COLORS["Positive"],
                f"{counts['Positive']/total*100:.1f}%"
            )

        with c3:

            metric_card(
                "Negative",
                counts["Negative"],
                COLORS["Negative"],
                f"{counts['Negative']/total*100:.1f}%"
            )

        with c4:

            metric_card(
                "Neutral",
                counts["Neutral"],
                COLORS["Neutral"],
                f"{counts['Neutral']/total*100:.1f}%"
            )

        st.markdown("### Latest news")

        search_col, sort_col = st.columns([2, 1])

        with search_col:

            search = st.text_input(
                "Search headlines",
                placeholder="Search results...",
                label_visibility="collapsed"
            )

        with sort_col:

            sort = st.selectbox(
                "Sort",
                [
                    "Latest first",
                    "Highest confidence",
                    "Lowest confidence"
                ],
                label_visibility="collapsed"
            )

        display_df = filtered.copy()

        if search:

            display_df = display_df[
                display_df["headline"].str.contains(
                    search,
                    case=False,
                    regex=False,
                    na=False
                )
            ]

        if sort == "Latest first":

            display_df = display_df.sort_values(
                "date",
                ascending=False
            )

        else:

            display_df = display_df.sort_values(
                "confidence",
                ascending=(
                    sort == "Lowest confidence"
                )
            )

        per_page = 6

        total_pages = max(
            1,
            (len(display_df) + per_page - 1)
            // per_page
        )

        if st.session_state.get(
            "article_page", 1
        ) > total_pages:

            st.session_state["article_page"] = 1

        if total_pages > 1:

            page = st.selectbox(
                "Page",
                list(range(1, total_pages + 1)),
                key="article_page"
            )

        else:

            page = 1

        start = (page - 1) * per_page

        page_df = display_df.iloc[
            start:start + per_page
        ]

        if page_df.empty:

            st.info("No matching headlines.")

        for _, row in page_df.iterrows():

            sentiment = row["sentiment"]
            color = COLORS.get(sentiment, "#64748B")

            with st.container(border=True):

                image_url = str(
                    row.get("image", "")
                )

                if image_url.startswith(
                    ("https://", "http://")
                ):

                    image_col, content_col = st.columns(
                        [1, 4]
                    )

                    with image_col:

                        try:

                            st.image(
                                image_url,
                                use_container_width=True
                            )

                        except Exception:

                            st.caption("Image unavailable")

                else:

                    content_col = st.container()

                with content_col:

                    sentiment_badge(sentiment)

                    date = (
                        row["date"].strftime(
                            "%d %b %Y, %H:%M UTC"
                        )
                        if pd.notna(row["date"])
                        else "Date unavailable"
                    )

                    description = str(
                        row.get("description", "")
                    )

                    if len(description) > 240:

                        description = (
                            description[:240] + "..."
                        )

                    # FIXED: Direct HTML rendering

                    render_html(f"""
                    <div class="news-title">
                        {safe(row['headline'])}
                    </div>
                    <div class="news-meta">
                        {safe(row['source'])} · {safe(date)}
                    </div>
                    <div class="news-description">
                        {safe(description)}
                    </div>
                    """)

                    confidence_bar(
                        row["confidence"],
                        color
                    )

                    if not row["reliable"]:

                        st.caption(
                            "⚠ " + str(row["status"])
                        )

                    url = str(
                        row.get("url", "")
                    )

                    if url.startswith(
                        ("https://", "http://")
                    ):

                        st.link_button(
                            "Read article ↗",
                            url
                        )


# ==========================================
# ANALYTICS TAB
# ==========================================

with analytics_tab:

    if filtered.empty:

        with st.container(border=True):

            st.info("Fetch news to view analytics.")

    else:

        total = len(filtered)

        distribution = (
            filtered["sentiment"]
            .value_counts()
            .reindex(SENTIMENTS, fill_value=0)
            .rename_axis("Sentiment")
            .reset_index(name="Count")
        )

        # SPECIAL ANALYTICS BOX

        with st.container(
            border=True,
            key="analytics_panel"
        ):

            render_html("""
            <div class="analytics-heading">
                Sentiment Analytics
            </div>
            """)

            a1, a2, a3 = st.columns(3)

            with a1:

                metric_card(
                    "Average confidence",
                    f"{filtered['confidence'].mean():.1f}%",
                    BLUE
                )

            with a2:

                metric_card(
                    "News sources",
                    filtered["source"].nunique(),
                    "#7C3AED"
                )

            with a3:

                metric_card(
                    "Uncertain predictions",
                    int((~filtered["reliable"]).sum()),
                    "#D97706"
                )

            st.divider()

            left, right = st.columns(2)

            # DONUT CHART

            with left:

                donut = go.Figure(
                    go.Pie(
                        labels=distribution["Sentiment"],
                        values=distribution["Count"],
                        hole=0.72,
                        sort=False,
                        marker=dict(
                            colors=[
                                COLORS[s]
                                for s in distribution[
                                    "Sentiment"
                                ]
                            ],
                            line=dict(
                                color="#FFFFFF",
                                width=4
                            )
                        ),
                        textinfo="percent",
                        hovertemplate=(
                            "%{label}: %{value} articles"
                            "<extra></extra>"
                        )
                    )
                )

                donut.update_layout(
                    title="Sentiment distribution",
                    annotations=[
                        dict(
                            text=(
                                f"<b>{total}</b>"
                                "<br>Articles"
                            ),
                            x=0.5,
                            y=0.5,
                            font_size=19,
                            showarrow=False
                        )
                    ]
                )

                show_chart(
                    donut,
                    360,
                    key="sentiment_donut"
                )

            # BAR CHART

            with right:

                bar = px.bar(
                    distribution,
                    x="Sentiment",
                    y="Count",
                    color="Sentiment",
                    color_discrete_map=COLORS,
                    text="Count",
                    title="Sentiment comparison"
                )

                bar.update_traces(
                    textposition="outside",
                    cliponaxis=False
                )

                bar.update_layout(
                    showlegend=False,
                    xaxis_title="",
                    yaxis_title="Articles"
                )

                show_chart(
                    bar,
                    360,
                    key="sentiment_bar"
                )

            st.divider()

            # SENTIMENT TRENDS

            trend_df = filtered.dropna(
                subset=["date"]
            ).copy()

            if not trend_df.empty:

                trend_df["Day"] = (
                    trend_df["date"].dt.floor("D")
                )

                trend = (
                    trend_df.groupby(
                        ["Day", "sentiment"]
                    )
                    .size()
                    .unstack(fill_value=0)
                    .reindex(
                        columns=SENTIMENTS,
                        fill_value=0
                    )
                    .stack()
                    .reset_index(name="Articles")
                )

                trend.columns = [
                    "Date",
                    "Sentiment",
                    "Articles"
                ]

                trend_chart = px.line(
                    trend,
                    x="Date",
                    y="Articles",
                    color="Sentiment",
                    color_discrete_map=COLORS,
                    markers=True,
                    title="Sentiment trends"
                )

                trend_chart.update_traces(
                    line=dict(width=3)
                )

                trend_chart.update_layout(
                    xaxis_title="Publication date",
                    legend_title=""
                )

                show_chart(
                    trend_chart,
                    330,
                    key="sentiment_trend"
                )

            else:

                st.caption(
                    "Publication dates unavailable."
                )

            st.divider()

            b1, b2 = st.columns(2)

            # SOURCE ANALYSIS

            with b1:

                top_sources = (
                    filtered["source"]
                    .value_counts()
                    .head(8)
                    .index
                )

                source_data = filtered[
                    filtered["source"].isin(
                        top_sources
                    )
                ]

                source_counts = (
                    source_data.groupby(
                        ["source", "sentiment"]
                    )
                    .size()
                    .reset_index(name="Articles")
                )

                source_chart = px.bar(
                    source_counts,
                    x="Articles",
                    y="source",
                    color="sentiment",
                    orientation="h",
                    color_discrete_map=COLORS,
                    title="Sentiment by source"
                )

                source_chart.update_layout(
                    barmode="stack",
                    yaxis_title="",
                    legend_title=""
                )

                show_chart(
                    source_chart,
                    370,
                    key="source_chart"
                )

            # CONFIDENCE DISTRIBUTION

            with b2:

                confidence_chart = px.histogram(
                    filtered,
                    x="confidence",
                    color="sentiment",
                    color_discrete_map=COLORS,
                    nbins=12,
                    title="Confidence distribution"
                )

                confidence_chart.update_layout(
                    barmode="overlay",
                    xaxis_title="Confidence (%)",
                    yaxis_title="Articles",
                    legend_title=""
                )

                confidence_chart.update_traces(
                    opacity=0.7
                )

                show_chart(
                    confidence_chart,
                    370,
                    key="confidence_histogram"
                )

            st.divider()

            # AVERAGE CONFIDENCE

            average = (
                filtered.groupby("sentiment")[
                    "confidence"
                ]
                .mean()
                .reset_index()
            )

            avg_chart = px.bar(
                average,
                x="confidence",
                y="sentiment",
                color="sentiment",
                orientation="h",
                color_discrete_map=COLORS,
                text_auto=".1f",
                title="Average confidence by sentiment"
            )

            avg_chart.update_layout(
                showlegend=False,
                xaxis_range=[0, 105],
                xaxis_title="Confidence (%)",
                yaxis_title=""
            )

            show_chart(
                avg_chart,
                280,
                key="average_confidence"
            )

        # EXPORT SECTION

        with st.container(border=True):

            st.markdown("### Export")

            export_df = filtered.drop(
                columns=["image"],
                errors="ignore"
            )

            st.dataframe(
                export_df[
                    [
                        "headline",
                        "sentiment",
                        "confidence",
                        "source",
                        "date"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download CSV",
                data=export_df.to_csv(index=False),
                file_name="news_analytics.csv",
                mime="text/csv"
            )


# ==========================================
# CUSTOM PREDICTION TAB
# ==========================================

with predict_tab:

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown("### Analyze headline")

            examples = {
                "Custom headline": "",
                "Positive example":
                    "Scientists discover promising cancer treatment",
                "Negative example":
                    "Thousands lose jobs as company shuts down",
                "Neutral example":
                    "Parliament session scheduled for Monday"
            }

            example = st.selectbox(
                "Examples",
                list(examples.keys())
            )

            text = st.text_area(
                "Headline",
                value=examples[example],
                key=f"input_{example}",
                height=160,
                placeholder="Enter a news headline..."
            )

            if st.button(
                "Predict sentiment",
                type="primary",
                use_container_width=True
            ):

                if not text.strip():

                    st.warning("Enter a headline.")

                else:

                    try:

                        with st.spinner("Predicting..."):

                            st.session_state[
                                "custom_result"
                            ] = predictor.predict(text)

                            st.session_state[
                                "custom_text"
                            ] = text

                    except Exception as e:

                        st.error(
                            f"Prediction failed: {e}"
                        )

    with right:

        with st.container(border=True):

            st.markdown("### Result")

            if "custom_result" not in st.session_state:

                st.info("No prediction yet.")

            else:

                result = st.session_state[
                    "custom_result"
                ]

                sentiment = result["sentiment"]

                color = COLORS.get(
                    sentiment,
                    "#64748B"
                )

                background = BACKGROUNDS.get(
                    sentiment,
                    "#F1F5F9"
                )

                confidence = float(
                    result["confidence"]
                )

                st.caption(
                    st.session_state.get(
                        "custom_text", ""
                    )
                )

                render_html(f"""
                <div style="
                    background:{background};
                    border-radius:14px;
                    padding:25px;
                    text-align:center;
                    margin:12px 0;
                ">
                    <div style="
                        color:{color};
                        font-size:36px;
                        font-weight:750;
                    ">
                        {safe(sentiment)}
                    </div>

                    <div style="
                        color:{color};
                        font-size:17px;
                        margin-top:6px;
                    ">
                        {confidence:.1f}% confidence
                    </div>
                </div>
                """)

                probabilities = result.get(
                    "probabilities",
                    {}
                )

                if probabilities:

                    for label in SENTIMENTS:

                        confidence_bar(
                            probabilities.get(label, 0),
                            COLORS[label],
                            label
                        )

                else:

                    confidence_bar(
                        confidence,
                        color
                    )

                if not result.get(
                    "reliable",
                    confidence >= 60
                ):

                    st.warning(
                        result.get(
                            "status",
                            "Low confidence"
                        )
                    )


# ==========================================
# MODEL PERFORMANCE TAB
# ==========================================

with model_tab:

    config = predictor.config

    accuracy = config.get("test_accuracy")
    macro_f1 = config.get("macro_f1")

    m1, m2, m3, m4 = st.columns(4)

    with m1:

        metric_card(
            "Test accuracy",
            f"{accuracy*100:.2f}%"
            if accuracy is not None
            else "N/A",
            BLUE
        )

    with m2:

        metric_card(
            "Macro F1",
            f"{macro_f1:.4f}"
            if macro_f1 is not None
            else "N/A",
            "#7C3AED"
        )

    with m3:

        metric_card(
            "Vocabulary",
            f"{config.get('max_words', 0):,}",
            "#16A34A"
        )

    with m4:

        metric_card(
            "Parameters",
            f"{predictor.model.count_params():,}",
            "#D97706"
        )

    st.markdown("### Evaluation")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown("#### Confusion matrix")

            if os.path.exists(
                "results/confusion_matrix.png"
            ):

                st.image(
                    "results/confusion_matrix.png",
                    use_container_width=True
                )

            else:

                st.info("Not available")

    with right:

        with st.container(border=True):

            st.markdown("#### Training performance")

            if os.path.exists(
                "results/training_graph.png"
            ):

                st.image(
                    "results/training_graph.png",
                    use_container_width=True
                )

            else:

                st.info("Not available")

    # TRAINING ANALYTICS

    if os.path.exists(
        "results/training_log.csv"
    ):

        try:

            logs = pd.read_csv(
                "results/training_log.csv"
            )

            logs["epoch"] = logs["epoch"] + 1

            with st.expander("Training analytics"):

                c1, c2 = st.columns(2)

                with c1:

                    columns = [
                        c for c in [
                            "accuracy",
                            "val_accuracy"
                        ]
                        if c in logs.columns
                    ]

                    if columns:

                        fig = px.line(
                            logs,
                            x="epoch",
                            y=columns,
                            markers=True,
                            title="Accuracy"
                        )

                        show_chart(
                            fig,
                            key="training_accuracy"
                        )

                with c2:

                    columns = [
                        c for c in [
                            "loss",
                            "val_loss"
                        ]
                        if c in logs.columns
                    ]

                    if columns:

                        fig = px.line(
                            logs,
                            x="epoch",
                            y=columns,
                            markers=True,
                            title="Loss"
                        )

                        show_chart(
                            fig,
                            key="training_loss"
                        )

                if "val_macro_f1" in logs.columns:

                    fig = px.line(
                        logs,
                        x="epoch",
                        y="val_macro_f1",
                        markers=True,
                        title="Validation Macro F1"
                    )

                    show_chart(
                        fig,
                        key="training_f1"
                    )

        except Exception as e:

            st.caption(
                f"Training logs unavailable: {e}"
            )

    # CLASSIFICATION REPORT

    if os.path.exists("results/report.txt"):

        with st.expander("Classification report"):

            with open(
                "results/report.txt",
                encoding="utf-8"
            ) as f:

                report = f.read()

            st.code(
                report,
                language="text"
            )

            st.download_button(
                "Download report",
                data=report,
                file_name="model_report.txt",
                mime="text/plain"
            )

    # MODEL ARCHITECTURE

    with st.expander("Model architecture"):

        architecture = []

        for layer in predictor.model.layers:

            architecture.append({
                "Layer": layer.name,
                "Type": layer.__class__.__name__,
                "Parameters": layer.count_params()
            })

        st.dataframe(
            pd.DataFrame(architecture),
            use_container_width=True,
            hide_index=True
        )

    # INCORRECT PREDICTIONS

    if os.path.exists(
        "results/incorrect_predictions.csv"
    ):

        with st.expander("Incorrect predictions"):

            errors = pd.read_csv(
                "results/incorrect_predictions.csv"
            )

            st.caption(
                f"{len(errors):,} incorrect predictions"
            )

            st.dataframe(
                errors,
                use_container_width=True,
                hide_index=True
            )


# ==========================================
# FOOTER
# ==========================================

render_html("""
<div class="footer">
    NewsPulse AI · AI predictions may be inaccurate.
</div>
""")
