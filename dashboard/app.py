import os
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# FLOWGUARD - INTELLIGENT NETWORK TRAFFIC PROFILING
# ---------------------------------------------------------

st.set_page_config(
    page_title="FlowGuard | Network Traffic Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

FEATURES_PATH = os.path.join(DATA_DIR, "processed_features.parquet")
LABELS_PATH = os.path.join(DATA_DIR, "labels.parquet")
DAY_PATH = os.path.join(DATA_DIR, "day_info.parquet")
ATTACK_PATH = os.path.join(DATA_DIR, "attempted_category.parquet")

KMEANS_PATH = os.path.join(MODEL_DIR, "clustering", "minibatch_kmeans.pkl")
PCA_PATH = os.path.join(MODEL_DIR, "dimensionality_reduction", "pca_95.pkl")
ISOLATION_PATH = os.path.join(MODEL_DIR, "anomaly", "isolation_forest.pkl")
LOF_PATH = os.path.join(MODEL_DIR, "anomaly", "lof.pkl")
SIMILARITY_MODEL_PATH = os.path.join(MODEL_DIR, "similarity", "knn_similarity.pkl")
SIMILARITY_DATA_PATH = os.path.join(DATA_DIR, "similarity_sample.parquet")
SIMILARITY_LABELS_PATH = os.path.join(DATA_DIR, "similarity_labels.parquet")


# ------------------------- STYLE -------------------------

st.markdown("""
<style>
/* ---------- GLOBAL PAGE COLOURS ---------- */
:root {
    color-scheme: light;
    --fg-bg: #f4f7fb;
    --fg-card: #ffffff;
    --fg-text: #172b4d;
    --fg-muted: #52677f;
    --fg-border: #d9e2ec;
    --fg-navy: #12334d;
    --fg-teal: #159b83;
}

html, body, [data-testid="stAppViewContainer"], .stApp,
[data-testid="stMain"], [data-testid="stMainBlockContainer"] {
    background: var(--fg-bg) !important;
    color: var(--fg-text) !important;
}

/* Force readable text in the main page, including markdown and captions */
[data-testid="stMain"] p,
[data-testid="stMain"] span,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] small,
[data-testid="stMain"] strong,
[data-testid="stMain"] em,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {
    color: var(--fg-text) !important;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] * {
    color: var(--fg-muted) !important;
}

/* ---------- SIDEBAR ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102b43 0%, #173b55 100%) !important;
}
[data-testid="stSidebar"] * {
    color: #f4f8fc !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #d4e2ed !important;
}

/* ---------- HEADINGS ---------- */
.main-title {
    color: #12334d !important;
    font-size: 2.15rem;
    font-weight: 800;
    margin-bottom: 0;
}
.sub-title {
    color: #526b82 !important;
    font-size: 0.98rem;
    margin-top: 0.1rem;
    margin-bottom: 1.2rem;
}

/* ---------- KPI CARDS ---------- */
div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid var(--fg-border) !important;
    padding: 14px 16px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(20, 50, 75, 0.05);
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] label *,
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] *,
div[data-testid="stMetricDelta"],
div[data-testid="stMetricDelta"] * {
    color: var(--fg-text) !important;
}

/* ---------- INPUTS, SELECTORS AND MULTISELECTS ---------- */
[data-testid="stMain"] input,
[data-testid="stMain"] textarea,
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="input"] > div {
    background-color: #ffffff !important;
    color: #172b4d !important;
    border-color: #bdcbd9 !important;
}
[data-testid="stMain"] input::placeholder,
[data-testid="stMain"] textarea::placeholder {
    color: #687d91 !important;
    opacity: 1 !important;
}
[data-baseweb="popover"], [data-baseweb="menu"],
[role="listbox"], [role="option"] {
    background-color: #ffffff !important;
    color: #172b4d !important;
}
[role="option"] * {
    color: #172b4d !important;
}

/* ---------- BUTTONS ---------- */
[data-testid="stMain"] .stButton button,
[data-testid="stMain"] .stDownloadButton button {
    background: #126e68 !important;
    color: #ffffff !important;
    border: 1px solid #126e68 !important;
    border-radius: 8px;
}
[data-testid="stMain"] .stButton button *,
[data-testid="stMain"] .stDownloadButton button * {
    color: #ffffff !important;
}
[data-testid="stMain"] .stButton button:hover,
[data-testid="stMain"] .stDownloadButton button:hover {
    background: #0d5753 !important;
    border-color: #0d5753 !important;
}

/* ---------- TABLES AND DATAFRAMES ---------- */
[data-testid="stMain"] [data-testid="stDataFrame"],
[data-testid="stMain"] [data-testid="stTable"] {
    background: #ffffff !important;
    color: #172b4d !important;
}
[data-testid="stMain"] [data-testid="stDataFrame"] *,
[data-testid="stMain"] [data-testid="stTable"] * {
    color: #172b4d !important;
}

/* ---------- TABS, EXPANDERS AND ALERTS ---------- */
[data-testid="stMain"] [data-testid="stExpander"],
[data-testid="stMain"] [data-testid="stExpander"] details,
[data-testid="stMain"] [data-testid="stExpander"] summary {
    background: #ffffff !important;
    color: #172b4d !important;
}
[data-testid="stMain"] [data-testid="stAlert"] * {
    color: #172b4d !important;
}
[data-testid="stMain"] [data-baseweb="tab-list"] {
    background: transparent !important;
}
[data-testid="stMain"] button[role="tab"] {
    color: #344b63 !important;
}
[data-testid="stMain"] button[role="tab"][aria-selected="true"] {
    color: #087f73 !important;
}

/* ---------- CUSTOM NOTE ---------- */
.section-note {
    background: #e5f3f0 !important;
    border-left: 4px solid #159b83;
    padding: 10px 14px;
    border-radius: 6px;
    color: #234b58 !important;
    margin: 8px 0 16px 0;
}
.section-note * {
    color: #234b58 !important;
}
</style>
""", unsafe_allow_html=True)


# ------------------------- DATA LOADING -------------------------

@st.cache_data(show_spinner="Loading processed network traffic data...")
def load_data():
    X = pd.read_parquet(FEATURES_PATH)
    labels = pd.read_parquet(LABELS_PATH).squeeze("columns")
    days = pd.read_parquet(DAY_PATH).squeeze("columns")
    try:
        attempted = pd.read_parquet(ATTACK_PATH).squeeze("columns")
    except Exception:
        attempted = pd.Series(index=X.index, dtype="object")
    return X, labels, days, attempted


@st.cache_resource(show_spinner=False)
def load_model(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None


def get_sample(X, labels, days, n=30000, seed=42):
    count = min(n, len(X))
    sample = X.sample(n=count, random_state=seed)
    idx = sample.index
    return sample, labels.loc[idx], days.loc[idx]


def add_header(title, subtitle):
    st.markdown(f'<div class="main-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-title">{subtitle}</div>', unsafe_allow_html=True)


def safe_download_button(df, filename, label="Download CSV"):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv,
        file_name=filename,
        mime="text/csv"
    )


def benign_malicious(labels):
    return labels.map(lambda value: "BENIGN" if value == "BENIGN" else "MALICIOUS")


def plotly_layout(fig, height=380):
    """Apply a consistent high-contrast theme to every Plotly chart."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=25, t=55, b=55),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(
            family="Arial, sans-serif",
            size=13,
            color="#172b4d"
        ),
        title_font=dict(color="#12334d", size=17),
        legend=dict(
            font=dict(color="#172b4d", size=12),
            title_font=dict(color="#172b4d", size=12),
            bgcolor="rgba(255,255,255,0.85)"
        ),
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor="#9aabba",
            font=dict(color="#172b4d", size=13)
        ),
        uniformtext=dict(minsize=10, mode="hide")
    )

    # Explicit axis styling prevents light/white tick labels from disappearing
    # against the dashboard's white chart background.
    fig.update_xaxes(
        showline=True,
        linecolor="#8093a6",
        linewidth=1,
        showgrid=True,
        gridcolor="#e5ebf1",
        zerolinecolor="#c5d0da",
        tickfont=dict(color="#263c53", size=11),
        title_font=dict(color="#172b4d", size=13),
        automargin=True
    )
    fig.update_yaxes(
        showline=True,
        linecolor="#8093a6",
        linewidth=1,
        showgrid=True,
        gridcolor="#e5ebf1",
        zerolinecolor="#c5d0da",
        tickfont=dict(color="#263c53", size=11),
        title_font=dict(color="#172b4d", size=13),
        automargin=True
    )

    # Ensure labels inside bars, pie slices, heatmaps and annotations are legible.
    fig.update_traces(textfont=dict(color="#172b4d", size=11))
    if fig.layout.annotations:
        fig.update_annotations(font=dict(color="#172b4d", size=11))
    if fig.layout.coloraxis:
        fig.update_layout(coloraxis_colorbar=dict(
            tickfont=dict(color="#172b4d", size=11),
            title_font=dict(color="#172b4d", size=12)
        ))
    return fig


# ------------------------- LOAD FILES -------------------------

st.sidebar.markdown("## 🛡️ FlowGuard")
st.sidebar.caption("Intelligent Network Traffic Profiling & Anomaly Detection")
st.sidebar.markdown("---")

required_files = [FEATURES_PATH, LABELS_PATH, DAY_PATH]
missing = [path for path in required_files if not os.path.exists(path)]

if missing:
    st.error("Required processed data files were not found.")
    st.write("Expected files:")
    for path in missing:
        st.code(path)
    st.info("Keep the dashboard folder inside FlowGuard_Project and preserve the recommended data/processed structure.")
    st.stop()

X, labels, days, attempted = load_data()
binary = benign_malicious(labels)

pages = [
    "Overview",
    "Data Overview",
    "EDA",
    "Clustering",
    "Anomaly Detection",
    "Similarity Search",
    "Dashboard",
    "About"
]

page = st.sidebar.radio("Navigation", pages, index=0)
st.sidebar.markdown("---")
st.sidebar.caption(f"Records loaded: {len(X):,}")
st.sidebar.caption(f"Features: {X.shape[1]}")


# ------------------------- OVERVIEW -------------------------

if page == "Overview":
    add_header(
        "FlowGuard",
        "Intelligent Network Traffic Profiling & Anomaly Detection"
    )
    st.markdown(
        "Explore network traffic patterns, discover behavioural groups, "
        "investigate potential anomalies, and retrieve similar network flows."
    )

    total = len(X)
    benign_count = int((labels == "BENIGN").sum())
    malicious_count = total - benign_count

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{total:,}")
    c2.metric("Features", f"{X.shape[1]:,}")
    c3.metric("Benign Traffic", f"{benign_count:,}")
    c4.metric("Malicious Traffic", f"{malicious_count:,}")

    left, right = st.columns(2)
    label_counts = binary.value_counts().rename_axis("Traffic Type").reset_index(name="Records")
    with left:
        fig = px.pie(
            label_counts, names="Traffic Type", values="Records",
            hole=0.55, title="Benign vs Malicious Traffic"
        )
        st.plotly_chart(plotly_layout(fig), use_container_width=True)
    with right:
        day_counts = days.value_counts().rename_axis("Day").reset_index(name="Records")
        fig = px.bar(
            day_counts, x="Day", y="Records",
            title="Network Traffic by Day", text_auto=".2s"
        )
        st.plotly_chart(plotly_layout(fig), use_container_width=True)

    st.subheader("What you can explore")
    cards = st.columns(4)
    descriptions = [
        ("Data Overview", "Dataset composition, labels, days and feature information."),
        ("EDA", "Feature distributions, traffic patterns and correlations."),
        ("Clustering", "Explore MiniBatch KMeans traffic groups and PCA projection."),
        ("Anomaly Detection", "Review potential unusual records identified by Isolation Forest."),
        ("Similarity Search", "Find network flows with characteristics close to a selected flow."),
        ("Dashboard", "View a consolidated summary of traffic and model outputs."),
        ("About", "Project objectives, methodology and limitations.")
    ]
    for i, (heading, body) in enumerate(descriptions):
        with cards[i % 4]:
            st.markdown(f"**{heading}**")
            st.caption(body)

    st.markdown(
        '<div class="section-note">Model outputs are analytical indicators. '
        'An anomaly is not automatically a confirmed cyberattack.</div>',
        unsafe_allow_html=True
    )


# ------------------------- DATA OVERVIEW -------------------------

elif page == "Data Overview":
    add_header("Data Overview", "Dataset exploration and composition")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(X):,}")
    c2.metric("Total Features", f"{X.shape[1]:,}")
    c3.metric("Traffic Labels", f"{labels.nunique():,}")
    c4.metric("Capture Days", f"{days.nunique():,}")

    label_counts = labels.value_counts().rename_axis("Label").reset_index(name="Records")
    day_counts = days.value_counts().rename_axis("Day").reset_index(name="Records")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            label_counts.sort_values("Records", ascending=True),
            x="Records", y="Label", orientation="h",
            title="Traffic Label Distribution",
            color="Records", color_continuous_scale="Teal"
        )
        st.plotly_chart(plotly_layout(fig, 520), use_container_width=True)
    with col2:
        fig = px.bar(
            day_counts, x="Day", y="Records",
            title="Day-wise Record Distribution",
            color="Records", color_continuous_scale="Blues"
        )
        st.plotly_chart(plotly_layout(fig), use_container_width=True)

    st.subheader("Label summary")
    st.dataframe(label_counts, use_container_width=True, hide_index=True)
    safe_download_button(label_counts, "flowguard_label_distribution.csv")

    st.subheader("Sample records")
    display_n = st.slider("Number of sample records", 5, 50, 10)
    preview = X.head(display_n).copy()
    preview.insert(0, "Actual Label", labels.loc[preview.index].values)
    preview.insert(1, "Day", days.loc[preview.index].values)
    st.dataframe(preview, use_container_width=True)
    safe_download_button(preview, "flowguard_sample_records.csv")


# ------------------------- EDA -------------------------

elif page == "EDA":
    add_header("Exploratory Data Analysis", "Explore feature behaviour and traffic patterns")

    sample, sample_labels, sample_days = get_sample(X, labels, days, n=30000)
    numeric_features = sample.select_dtypes(include=np.number).columns.tolist()

    st.markdown("#### Feature distribution")
    default_feature = "Flow Duration" if "Flow Duration" in numeric_features else numeric_features[0]
    selected_feature = st.selectbox(
        "Select a feature",
        numeric_features,
        index=numeric_features.index(default_feature)
    )

    plot_df = pd.DataFrame({
        selected_feature: sample[selected_feature].values,
        "Traffic Type": benign_malicious(sample_labels).values
    })
    fig = px.histogram(
        plot_df, x=selected_feature, color="Traffic Type",
        nbins=60, barmode="overlay", opacity=0.7,
        title=f"Distribution of {selected_feature}"
    )
    st.plotly_chart(plotly_layout(fig), use_container_width=True)

    st.markdown("#### Correlation heatmap")
    corr_features = st.multiselect(
        "Choose up to 12 numeric features",
        numeric_features,
        default=numeric_features[:min(8, len(numeric_features))]
    )
    if len(corr_features) >= 2:
        corr = sample[corr_features].corr()
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Feature Correlation Matrix"
        )
        st.plotly_chart(plotly_layout(fig, 500), use_container_width=True)
    else:
        st.info("Select at least two features to display correlations.")

    st.markdown("#### Traffic by day")
    day_traffic = pd.DataFrame({
        "Day": sample_days.values,
        "Traffic Type": benign_malicious(sample_labels).values
    }).value_counts().reset_index(name="Records")
    fig = px.bar(
        day_traffic, x="Day", y="Records", color="Traffic Type",
        barmode="group", title="Sample Traffic Distribution by Day"
    )
    st.plotly_chart(plotly_layout(fig), use_container_width=True)


# ------------------------- CLUSTERING -------------------------

elif page == "Clustering":
    add_header("Clustering", "Explore network traffic groups discovered by MiniBatch KMeans")

    model = load_model(KMEANS_PATH)
    pca_model = load_model(PCA_PATH)

    if model is None:
        st.warning("MiniBatch KMeans model was not found. Check models/clustering/minibatch_kmeans.pkl.")
        st.stop()

    sample, sample_labels, _ = get_sample(X, labels, days, n=20000)
    with st.spinner("Assigning sample records to clusters..."):
        cluster_ids = model.predict(sample)

    cluster_df = pd.DataFrame({
        "Cluster": cluster_ids.astype(str),
        "Actual Traffic": benign_malicious(sample_labels).values
    })
    cluster_counts = cluster_df["Cluster"].value_counts().sort_index().reset_index()
    cluster_counts.columns = ["Cluster", "Records"]

    c1, c2 = st.columns(2)
    c1.metric("Clusters", int(pd.Series(cluster_ids).nunique()))
    c2.metric("Records analysed", f"{len(sample):,}")

    left, right = st.columns(2)
    with left:
        fig = px.pie(
            cluster_counts, names="Cluster", values="Records",
            hole=0.5, title="Cluster Distribution"
        )
        st.plotly_chart(plotly_layout(fig), use_container_width=True)
    with right:
        cross = pd.crosstab(cluster_df["Cluster"], cluster_df["Actual Traffic"]).reset_index()
        cross_long = cross.melt(id_vars="Cluster", var_name="Actual Traffic", value_name="Records")
        fig = px.bar(
            cross_long, x="Cluster", y="Records", color="Actual Traffic",
            barmode="group", title="Actual Traffic Composition by Cluster"
        )
        st.plotly_chart(plotly_layout(fig), use_container_width=True)

    st.subheader("PCA visualization")
    if pca_model is not None:
        pca_input = sample.sample(n=min(3000, len(sample)), random_state=42)
        pca_labels = sample_labels.loc[pca_input.index]
        pca_clusters = model.predict(pca_input)
        reduced = pca_model.transform(pca_input)
        pca_df = pd.DataFrame({
            "PC1": reduced[:, 0],
            "PC2": reduced[:, 1],
            "Cluster": pca_clusters.astype(str),
            "Actual Traffic": benign_malicious(pca_labels).values
        })
        fig = px.scatter(
            pca_df, x="PC1", y="PC2", color="Cluster",
            symbol="Actual Traffic", opacity=0.65,
            title="PCA Projection of Network Traffic"
        )
        st.plotly_chart(plotly_layout(fig, 520), use_container_width=True)
    else:
        st.info("PCA model not found. PCA visualization is unavailable.")

    st.markdown(
        '<div class="section-note">Cluster IDs are arbitrary group identifiers; '
        'Cluster 0 does not automatically mean benign traffic.</div>',
        unsafe_allow_html=True
    )


# ------------------------- ANOMALY DETECTION -------------------------

elif page == "Anomaly Detection":
    add_header("Anomaly Detection", "Investigate potentially unusual network traffic")

    isolation_model = load_model(ISOLATION_PATH)
    lof_model = load_model(LOF_PATH)

    if isolation_model is None:
        st.warning("Isolation Forest model was not found. Check models/anomaly/isolation_forest.pkl.")
        st.stop()

    sample, sample_labels, _ = get_sample(X, labels, days, n=10000)
    with st.spinner("Scoring network traffic sample with Isolation Forest..."):
        predictions = isolation_model.predict(sample)
        decision_scores = isolation_model.decision_function(sample)

    anomaly_df = pd.DataFrame({
        "Record Index": sample.index,
        "Actual Label": sample_labels.values,
        "Actual Traffic": benign_malicious(sample_labels).values,
        "Prediction": np.where(predictions == -1, "Anomaly", "Normal"),
        "Anomaly Score": -decision_scores
    }, index=sample.index)

    anomaly_df["Flow Duration"] = sample["Flow Duration"].values if "Flow Duration" in sample else np.nan
    if "Total Fwd Packet" in sample:
        anomaly_df["Total Fwd Packet"] = sample["Total Fwd Packet"].values
    if "Total Bwd packets" in sample:
        anomaly_df["Total Bwd packets"] = sample["Total Bwd packets"].values

    anomaly_count = int((predictions == -1).sum())
    anomaly_rate = anomaly_count / len(sample) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records Scored", f"{len(sample):,}")
    c2.metric("Potential Anomalies", f"{anomaly_count:,}")
    c3.metric("Anomaly Rate", f"{anomaly_rate:.2f}%")
    c4.metric("Model", "Isolation Forest")

    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            anomaly_df, x="Anomaly Score", color="Prediction",
            nbins=50, title="Anomaly Score Distribution"
        )
        st.plotly_chart(plotly_layout(fig), use_container_width=True)
    with right:
        breakdown = anomaly_df["Prediction"].value_counts().reset_index()
        breakdown.columns = ["Prediction", "Records"]
        fig = px.pie(
            breakdown, names="Prediction", values="Records",
            hole=0.5, title="Normal vs Potential Anomaly"
        )
        st.plotly_chart(plotly_layout(fig), use_container_width=True)

    st.subheader("Potential anomaly records")
    top_n = st.slider("Number of records to display", 5, 50, 15)
    top_anomalies = anomaly_df[anomaly_df["Prediction"] == "Anomaly"].sort_values(
        "Anomaly Score", ascending=False
    ).head(top_n)
    st.dataframe(top_anomalies.reset_index(drop=True), use_container_width=True)
    safe_download_button(top_anomalies.reset_index(drop=True), "flowguard_potential_anomalies.csv")

    st.subheader("Actual label comparison (post-training evaluation)")
    evaluation = pd.crosstab(
        anomaly_df["Actual Traffic"],
        anomaly_df["Prediction"]
    )
    st.dataframe(evaluation, use_container_width=True)

    st.markdown(
        '<div class="section-note">Anomalies are potential outliers for investigation, '
        'not confirmed cyberattacks. The displayed anomaly rate depends on the model '
        'contamination setting and the selected sample.</div>',
        unsafe_allow_html=True
    )

    if lof_model is not None:
        st.caption(
            "The saved LOF model was trained with novelty=False. "
            "Its training-sample fit_predict results are not used to score new dashboard records."
        )


# ------------------------- SIMILARITY SEARCH -------------------------

elif page == "Similarity Search":
    add_header("Similarity Search", "Retrieve network flows with similar traffic characteristics")

    if not (os.path.exists(SIMILARITY_MODEL_PATH) and os.path.exists(SIMILARITY_DATA_PATH)
            and os.path.exists(SIMILARITY_LABELS_PATH)):
        st.warning("Similarity model or its reference sample files are missing.")
        st.info("Expected: models/similarity/knn_similarity.pkl and similarity_sample.parquet with similarity_labels.parquet.")
        st.stop()

    similarity_model = load_model(SIMILARITY_MODEL_PATH)

    @st.cache_data(show_spinner="Loading similarity reference records...")
    def load_similarity_reference():
        ref_X = pd.read_parquet(SIMILARITY_DATA_PATH)
        ref_y = pd.read_parquet(SIMILARITY_LABELS_PATH).squeeze("columns")
        return ref_X, ref_y

    ref_X, ref_y = load_similarity_reference()

    record_options = ref_X.index.tolist()
    query_index = st.selectbox(
        "Select a network flow record ID",
        record_options,
        index=min(100, len(record_options) - 1)
    )
    number_neighbours = st.slider("Number of similar flows", 3, 10, 5)

    if st.button("🔎 Search Similar Flows", type="primary"):
        query = ref_X.loc[[query_index]]
        distances, indices = similarity_model.kneighbors(
            query, n_neighbors=min(number_neighbours + 1, len(ref_X))
        )

        rows = []
        for distance, position in zip(distances[0], indices[0]):
            candidate_index = ref_X.index[position]
            if candidate_index == query_index:
                continue
            rows.append({
                "Record Index": candidate_index,
                "Traffic Label": ref_y.loc[candidate_index],
                "Cosine Distance": float(distance),
                "Similarity (%)": float((1 - distance) * 100)
            })
            if len(rows) == number_neighbours:
                break

        results = pd.DataFrame(rows)
        st.subheader("Selected flow")
        st.write(f"**Record ID:** {query_index}")
        st.write(f"**Actual label:** {ref_y.loc[query_index]}")
        st.dataframe(ref_X.loc[[query_index]], use_container_width=True)

        st.subheader("Most similar flows")
        st.dataframe(results.round(5), use_container_width=True)
        if not results.empty:
            fig = px.bar(
                results, x="Record Index", y="Similarity (%)",
                color="Traffic Label", title="Similarity of Retrieved Network Flows"
            )
            st.plotly_chart(plotly_layout(fig), use_container_width=True)
            safe_download_button(results, "flowguard_similar_flows.csv")


# ------------------------- CONSOLIDATED DASHBOARD -------------------------

elif page == "Dashboard":
    add_header("Security Dashboard", "Traffic insights and model outputs at a glance")

    sample, sample_labels, sample_days = get_sample(X, labels, days, n=10000)
    kmeans = load_model(KMEANS_PATH)
    isolation_model = load_model(ISOLATION_PATH)

    cluster_count = "Unavailable"
    if kmeans is not None:
        cluster_count = int(kmeans.n_clusters)
        cluster_predictions = kmeans.predict(sample)

    anomaly_count = None
    anomaly_rate = None
    anomaly_df = None
    if isolation_model is not None:
        anomaly_predictions = isolation_model.predict(sample)
        anomaly_scores = -isolation_model.decision_function(sample)
        anomaly_count = int((anomaly_predictions == -1).sum())
        anomaly_rate = anomaly_count / len(sample) * 100
        anomaly_df = pd.DataFrame({
            "Anomaly Score": anomaly_scores,
            "Prediction": np.where(anomaly_predictions == -1, "Anomaly", "Normal")
        }, index=sample.index)

    total = len(X)
    benign_count = int((labels == "BENIGN").sum())
    malicious_count = total - benign_count

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{total:,}")
    c2.metric("Features", f"{X.shape[1]}")
    c3.metric("Clusters", cluster_count)
    c4.metric("Potential Anomalies in Sample", f"{anomaly_count:,}" if anomaly_count is not None else "N/A")

    left, middle, right = st.columns(3)
    with left:
        traffic = pd.DataFrame({
            "Traffic Type": ["BENIGN", "MALICIOUS"],
            "Records": [benign_count, malicious_count]
        })
        fig = px.pie(traffic, names="Traffic Type", values="Records",
                     hole=0.5, title="Overall Traffic Distribution")
        st.plotly_chart(plotly_layout(fig), use_container_width=True)
    with middle:
        day_counts = days.value_counts().rename_axis("Day").reset_index(name="Records")
        fig = px.line(day_counts, x="Day", y="Records", markers=True,
                      title="Traffic by Capture Day")
        st.plotly_chart(plotly_layout(fig), use_container_width=True)
    with right:
        if anomaly_df is not None:
            fig = px.histogram(
                anomaly_df, x="Anomaly Score", color="Prediction",
                nbins=40, title="Anomaly Score Distribution (10K sample)"
            )
            st.plotly_chart(plotly_layout(fig), use_container_width=True)

    st.subheader("Cluster distribution (10K sample)")
    if kmeans is not None:
        cluster_counts = pd.Series(cluster_predictions).value_counts().sort_index().reset_index()
        cluster_counts.columns = ["Cluster", "Records"]
        fig = px.bar(cluster_counts, x="Cluster", y="Records",
                     title="MiniBatch KMeans Cluster Counts")
        st.plotly_chart(plotly_layout(fig), use_container_width=True)

    st.markdown(
        '<div class="section-note">Dashboard model metrics are calculated from the '
        'saved models and current processed dataset. Sample-based anomaly figures '
        'are not full-dataset counts.</div>',
        unsafe_allow_html=True
    )


# ------------------------- ABOUT -------------------------

elif page == "About":
    add_header("About FlowGuard", "Project information, objectives and methodology")

    st.subheader("Project overview")
    st.write(
        "FlowGuard is an unsupervised network traffic analytics project built using "
        "the CICIDS-2017 dataset. It explores network traffic profiles, potential "
        "anomalies, dimensionality reduction and similarity-based flow retrieval."
    )

    st.subheader("Project objectives")
    objectives = [
        "Understand and explore network traffic characteristics.",
        "Discover traffic groupings using unsupervised clustering.",
        "Reduce feature dimensions while preserving information.",
        "Identify unusual network flows for further investigation.",
        "Retrieve network flows with similar characteristics.",
        "Present findings through an interactive dashboard."
    ]
    for objective in objectives:
        st.markdown(f"- {objective}")

    st.subheader("Implemented techniques")
    methods = pd.DataFrame({
        "Area": [
            "Clustering",
            "Dimensionality Reduction",
            "Anomaly Detection",
            "Anomaly Detection",
            "Similarity Search"
        ],
        "Technique": [
            "MiniBatch KMeans",
            "PCA",
            "Isolation Forest",
            "Local Outlier Factor (offline evaluation)",
            "K-Nearest Neighbors with cosine distance"
        ],
        "Purpose": [
            "Discover traffic groups",
            "Reduce 115 features to 6 components",
            "Flag potential unusual records",
            "Identify local-density outliers in an evaluation sample",
            "Retrieve similar network flows"
        ]
    })
    st.dataframe(methods, use_container_width=True, hide_index=True)

    st.subheader("Technology stack")
    st.write("Python · Pandas · NumPy · Scikit-learn · Plotly · Streamlit · Parquet")

    st.subheader("Responsible interpretation")
    st.warning(
        "Anomaly detection results are indicators for investigation, not proof of an attack. "
        "Unsupervised clusters are not equivalent to known attack classes."
    )

    st.caption("FlowGuard — Intelligent Network Traffic Profiling & Anomaly Detection")
