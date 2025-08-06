import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="🛒 Grocery Recommendation", layout="centered")

st.title("🛍️ Smart Grocery Recommender")
st.markdown("Get product suggestions based on what you like and what others bought.")

# Load data with sampling (to avoid memory error)
@st.cache_data
def load_data():
    products = pd.read_csv('data/products.csv')
    products['product_name'] = products['product_name'].fillna('')
    
    orders = pd.read_csv('data/processed_order_data.csv', nrows=500000)
    
    # Filter top 3000 products
    top_products = orders['product_id'].value_counts().head(3000).index
    filtered = products[products['product_id'].isin(top_products)] \
        .drop_duplicates('product_id').reset_index(drop=True)
    
    return filtered, orders

filtered_products, order_data = load_data()

# Build TF-IDF model
@st.cache_resource
def build_models():
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(filtered_products['product_name'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    # Dummy collaborative R_hat for demo
    n_users = len(order_data['user_id'].unique())
    R_hat = np.random.rand(n_users, len(filtered_products))
    
    return cosine_sim, R_hat

cosine_sim, R_hat = build_models()

# Mapping
name_to_index = pd.Series(filtered_products.index, index=filtered_products['product_name'].str.lower()).drop_duplicates()

# Recommend function
def hybrid_recommend(user_index, product_name, top_n=5, alpha=0.7):
    product_name = product_name.lower()

    if product_name not in name_to_index:
        return None
    
    idx = name_to_index[product_name]
    
    # Collaborative
    svd_scores = R_hat[user_index]
    norm_scores = (svd_scores - svd_scores.min()) / (svd_scores.max() - svd_scores.min())
    
    # Content
    content_scores = cosine_sim[idx]
    
    # Final hybrid score
    final_scores = alpha * norm_scores + (1 - alpha) * content_scores
    top_indices = np.argsort(final_scores)[::-1][:top_n]
    
    return filtered_products.iloc[top_indices][['product_id', 'product_name']]

# UI Inputs
product_input = st.text_input("Product you like", "Organic Whole Milk")
alpha = st.slider("Hybrid Weight (SVD vs Content)", 0.0, 1.0, 0.7)

if st.button("🔍 Get Recommendations"):
    with st.spinner("Finding your products..."):
        results = hybrid_recommend(0, product_input, top_n=5, alpha=alpha)

    if results is not None and not results.empty:
        st.success("🎯 Top Recommendations For You :")
        for i, row in results.iterrows():
            name = row['product_name']
            search_query = name.replace(' ', '+')
            url = f"https://www.instacart.com/store/search?q={search_query}"
    
            st.markdown(f"🔸{name} [ → Buy Now 🛒]({url})", unsafe_allow_html=True)

    else:
        st.error("❌ Product not found in top 3000.")
