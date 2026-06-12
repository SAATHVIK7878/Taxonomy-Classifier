import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Product Taxonomy Classifier",
    page_icon="📦",
    layout="wide"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.block-container {
    padding-top: 2rem;
}

.prediction-card {
    padding: 15px;
    border-radius: 12px;
    background-color: #262730;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD ARTIFACTS
# =====================================================

@st.cache_resource
def load_resources():

    model = SentenceTransformer(
        "BAAI/bge-base-en-v1.5"
    )

    reducer = joblib.load(
        "models/umap_reducer.pkl"
    )

    cluster_centroids = joblib.load(
        "models/cluster_centroids_norm.pkl"
    )

    train_df = pd.read_pickle(
        "models/train_df.pkl"
    )

    return (
        model,
        reducer,
        cluster_centroids,
        train_df
    )

model, reducer, cluster_centroids, train_df = load_resources()

# =====================================================
# PREPROCESSING
# =====================================================

def preprocess(text):

    return (
        str(text)
        .lower()
        .strip()
    )

# =====================================================
# FIND TOP CLUSTERS
# =====================================================

def get_top_clusters(reduced_embedding):

    similarities = {}

    for cluster_id, centroid in cluster_centroids.items():

        score = cosine_similarity(
            reduced_embedding.reshape(1, -1),
            centroid.reshape(1, -1)
        )[0][0]

        similarities[cluster_id] = score

    top_clusters = sorted(
        similarities.items(),
        key=lambda x: x[1],
        reverse=True
    )[:5]

    return top_clusters

# =====================================================
# PREDICT
# =====================================================

def predict_product(product_title):

    embedding = model.encode(
        [preprocess(product_title)],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    reduced_embedding = reducer.transform(
        embedding
    )

    top_clusters = get_top_clusters(
        reduced_embedding[0]
    )

    predictions = []

    for cluster_id, score in top_clusters:

        categories = (
            train_df[
                train_df["cluster"] == cluster_id
            ]["category_path"]
            .value_counts()
            .head(3)
            .index
            .tolist()
        )

        for category in categories:

            predictions.append(
                (category, score, cluster_id)
            )

    final_predictions = []

    seen = set()

    for category, score, cluster_id in predictions:

        if category not in seen:

            final_predictions.append(
                (category, score, cluster_id)
            )

            seen.add(category)

        if len(final_predictions) == 3:
            break

    return final_predictions

# =====================================================
# UI HEADER
# =====================================================

st.title("📦 Product Taxonomy Classifier")

st.markdown(
    """
Classify electronic products into the most relevant taxonomy categories
using Embeddings + UMAP + Clustering.
"""
)

# =====================================================
# INPUT
# =====================================================

product_title = st.text_input(
    "Enter Product Title",
    placeholder="Dell Latitude 5430 Laptop Intel i5 16GB RAM 512GB SSD"
)

predict = st.button(
    "🚀 Predict Category",
    use_container_width=True
)

# =====================================================
# PREDICTION
# =====================================================

if predict:

    if product_title.strip() == "":

        st.warning(
            "Please enter a product title."
        )

    else:

        with st.spinner(
            "Generating Predictions..."
        ):

            predictions = predict_product(
                product_title
            )

        st.success(
            "Prediction Completed"
        )

        # =========================================
        # CONFIDENCE SCORES
        # =========================================

        st.subheader(
            "🎯 Top 3 Predictions"
        )

        raw_scores = np.array(
            [x[1] for x in predictions]
        )

        probs = np.exp(raw_scores)
        probs = probs / probs.sum()

        for idx, (
            (category, score, cluster_id),
            prob
        ) in enumerate(
            zip(predictions, probs),
            start=1
        ):

            st.markdown(
                f"### #{idx} {category}"
            )

            st.progress(
                float(prob)
            )

            st.caption(
                f"Confidence: {prob*100:.2f}%"
            )

        st.divider()

        # =========================================
        # CATEGORY TREE
        # =========================================

        st.subheader(
            "📂 Predicted Hierarchy"
        )

        best_category = predictions[0][0]

        hierarchy = best_category.split(
            " > "
        )

        if len(hierarchy) == 3:

            st.markdown(
                f"""
📦 **{hierarchy[0].title()}**

&nbsp;&nbsp;&nbsp;&nbsp;└── 📁 **{hierarchy[1].title()}**

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└── 🏷️ **{hierarchy[2].title()}**
"""
            )

        st.divider()

        # =========================================
        # SIMILAR PRODUCTS
        # =========================================

        st.subheader(
            "🔍 Similar Products"
        )

        best_cluster = predictions[0][2]

        cluster_products = train_df[
            train_df["cluster"]
            == best_cluster
        ]

        sample_products = (
            cluster_products[
                "combined_text"
            ]
            .sample(
                min(
                    5,
                    len(cluster_products)
                )
            )
            .tolist()
        )

        for product in sample_products:

            st.info(
                product[:150]
            )

        st.divider()

        # =========================================
        # RAW INPUT
        # =========================================

        st.subheader(
            "📝 Input Product"
        )

        st.code(product_title)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("📊 Model Details")

    st.markdown("""
**Embedding Model**

BAAI/bge-base-en-v1.5

---

**Dimensionality Reduction**

UMAP

---

**Clustering**

HDBSCAN

---

**Recommendation**

Top-3 Category Retrieval

---

**Evaluation Metrics**

Top-1 Accuracy: 52.47%

Top-3 Accuracy: 73.91%

MRR: 0.6188

---

**Dataset**

357 Taxonomy Categories

Product Titles + Descriptions
""")

    st.markdown("---")

    st.caption(
        "Internship Project • Product Taxonomy Classification"
    )