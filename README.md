# FlowGuard
## Intelligent Network Traffic Profiling & Anomaly Detection

FlowGuard is a network traffic analysis project that explores network-flow behaviour using exploratory data analysis, data preprocessing, clustering, dimensionality reduction, anomaly detection, and similarity search. A Streamlit dashboard provides an interactive interface for exploring the dataset and model outputs.

> **Project type:** Unsupervised learning / Network traffic analytics  
> **Primary objective:** Explore traffic patterns and identify records with unusual behaviour.  
> **Important:** Anomaly predictions are not automatically equivalent to confirmed malicious traffic. Model outputs should be interpreted alongside the dataset labels and evaluation results.

---

## Project Objectives

- Understand the structure and distribution of network-flow records.
- Clean and prepare traffic features for machine-learning workflows.
- Explore traffic patterns, protocols, ports, labels, and attack categories.
- Group traffic records using clustering.
- Reduce feature dimensionality using PCA.
- Investigate unusual traffic using Isolation Forest and Local Outlier Factor (LOF).
- Retrieve similar traffic records using cosine-distance nearest-neighbour search.
- Present key findings through an interactive Streamlit dashboard.

---

## Project Workflow

1. **Data Understanding** – inspect dataset dimensions, data types, duplicates, missing values, and distributions.
2. **Exploratory Data Analysis** – examine traffic labels, days, protocols, ports, feature distributions, and correlations.
3. **Data Preprocessing** – remove duplicate records, handle invalid values, engineer port and ICMP features, encode categorical features, transform skewed features, and scale numeric features.
4. **Clustering** – use MiniBatch K-Means to group network traffic.
5. **Dimensionality Reduction** – use PCA to retain at least 95% of the variance on the PCA training sample.
6. **Anomaly Detection** – evaluate Isolation Forest and Local Outlier Factor.
7. **Similarity Search** – retrieve records with similar feature patterns using cosine distance.
8. **Model Evaluation** – compare model results and document limitations.
9. **Dashboard** – explore the project through Streamlit and Plotly visualizations.

---

## Dataset

The project uses a network-flow dataset containing traffic features and labels.

| Item | Value |
|---|---:|
| Original records | 2,099,971 |
| Original columns | 90 |
| Duplicate records removed | 3,163 |
| Records after duplicate removal | 2,096,808 |
| Final model feature columns | 115 |
| BENIGN records after preprocessing | 1,582,539 |
| MALICIOUS records after preprocessing | 514,269 |

The final binary label distribution is approximately 75.47% BENIGN and 24.53% MALICIOUS.

### Data access

The raw and processed datasets are intentionally excluded from this Git repository because of their size and because datasets may have separate distribution/licensing terms.

To run the project locally:

1. Obtain the source dataset through the permitted source or project-provided copy.
2. Place it at `data/Raw/final_df.csv`.
3. Run the notebooks in order to create the processed data and model artifacts.

Do not commit private, restricted, or very large datasets to the repository.

---

## Methods and Models

### Clustering
- MiniBatch K-Means
- Baseline cluster count: `k = 2`
- Cluster quality reviewed using silhouette score and comparison with available labels.

### Dimensionality Reduction
- Principal Component Analysis (PCA)
- Six components retained 95.55% of the variance in the 100,000-record PCA sample.

### Anomaly Detection
- Isolation Forest
- Local Outlier Factor (LOF)

The anomaly models were evaluated on samples. The contamination setting influences the proportion of records classified as anomalies; therefore, an anomaly label must not be treated as a definitive malicious-traffic classification.

### Similarity Search
- Nearest Neighbours
- Cosine distance
- Five nearest reference records returned for a selected record.
- Similarity percentage is calculated from cosine distance; it is **not** a probability or confidence score.

---

## Evaluation Summary

The following results were obtained during the project experiments:

| Method | Evaluation | Result |
|---|---|---:|
| MiniBatch K-Means | Adjusted Rand Index (ARI) | -0.0385 |
| MiniBatch K-Means | Normalized Mutual Information (NMI) | 0.0099 |
| PCA + K-Means | ARI (100k comparison sample) | -0.0402 |
| PCA + K-Means | NMI (100k comparison sample) | 0.0107 |
| Isolation Forest | Accuracy (50k sample) | 0.62 |
| Isolation Forest | Malicious-class F1-score (50k sample) | 0.23 |
| LOF | Accuracy (5k sample) | 0.65 |
| LOF | Malicious-class F1-score (5k sample) | 0.28 |
| PCA | Variance retained | 95.55% |

**Interpretation and limitations**

- The low ARI and NMI values indicate that the two K-Means clusters do not align meaningfully with the BENIGN/MALICIOUS labels.
- PCA improved the silhouette score in the comparison experiment, but did not materially improve alignment with the binary labels.
- Isolation Forest and LOF produced limited malicious-class detection performance in the reported experiments.
- Isolation Forest and LOF were evaluated on different sample sizes, so their metrics are not a controlled head-to-head comparison.
- Similarity percentages describe feature-space closeness, not the probability that two records have the same class.
- Results are exploratory and should not be used as a production network-security verdict.

---

## Dashboard Features

The Streamlit dashboard includes the following sections:

1. **Overview** – project-level metrics and traffic summaries.
2. **Data Overview** – dataset labels, day distribution, and sample records.
3. **EDA** – feature distributions, correlations, and traffic patterns.
4. **Clustering** – cluster distribution and cluster-versus-label exploration.
5. **Anomaly Detection** – anomaly scores, predicted groups, and downloadable results.
6. **Similarity Search** – find traffic records with similar feature patterns.
7. **Dashboard** – consolidated traffic and model visualizations.
8. **About** – project methodology, objectives, and limitations.

---

## Project Structure

```text
FlowGuard_Project/
├── data/
│   ├── Raw/
│   └── processed/
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_Data_Preprocessing.ipynb
│   ├── 04_Clustering.ipynb
│   ├── 05_Dimensionality_Reduction.ipynb
│   ├── 06_Anomaly_Detection.ipynb
│   ├── 07_Similarity_Search.ipynb
│   └── 08_Model_Evaluation.ipynb
├── models/
│   ├── clustering/
│   ├── anomaly/
│   ├── dimensionality_reduction/
│   └── similarity/
├── reports/
│   └── figures/
├── src/
├── dashboard/
│   └── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Dataset files and serialized model artifacts are excluded by `.gitignore`. The notebooks generate these artifacts when run locally.

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd FlowGuard_Project
```

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare data and model artifacts

Place the permitted source dataset at `data/Raw/final_df.csv`, then run the notebooks in numerical order. The dashboard expects the processed Parquet files and trained model files to exist in the paths used by `dashboard/app.py`.

### 5. Launch the dashboard

From the project root directory:

```bash
streamlit run dashboard/app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

> The dashboard will not be fully functional from a fresh Git clone until the required processed datasets and model artifacts have been generated locally. These files are excluded from GitHub to keep the repository manageable.

---

## Requirements

The main project dependencies are listed in `requirements.txt`, including:

- Python
- NumPy
- Pandas
- scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- PyArrow
- Joblib

---

## Future Improvements

- Evaluate models using consistent, stratified samples and additional metrics.
- Investigate feature selection and alternative clustering methods.
- Improve malicious-traffic detection while carefully handling class imbalance.
- Test model generalization on separate, unseen traffic data.
- Add model versioning, reproducible experiment tracking, and automated tests.
- Improve dashboard monitoring and reporting capabilities.

---

## Disclaimer

FlowGuard is an educational and analytical project. Its outputs are intended for learning and exploratory analysis, not as a standalone intrusion detection or incident-response system. Validate findings with appropriate security tools and expert review before taking operational action.
