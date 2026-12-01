
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Hotel Finder AI",
    page_icon="🏨",
    layout="wide"
)

# Kaydedilmiş modelleri yükle
@st.cache_resource
def load_models():
    vectorizer = joblib.load("hotel_tfidf_vectorizer.pkl")
    tfidf = joblib.load("hotel_tfidf_matrix.pkl")
    similarity = joblib.load("hotel_similarity.pkl")
    hotel_reviews = pd.read_pickle("hotel_reviews.pkl")

    return vectorizer, tfidf, similarity, hotel_reviews


hotel_tfidf_vectorizer, hotel_tfidf, similarity, hotel_reviews = load_models()


# Otel öneri fonksiyonu
def recommend_hotels(hotel_name, n=5):

    idx = hotel_reviews[
        hotel_reviews["Hotel_Name"] == hotel_name
    ].index[0]

    scores = list(enumerate(similarity[idx]))
    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    scores = scores[1:n+1]

    recommendations = []

    for i, score in scores:
        recommendations.append({
            "Hotel_Name": hotel_reviews.iloc[i]["Hotel_Name"],
            "Similarity_Score": round(score, 3)
        })

    return pd.DataFrame(recommendations)


# Arayüz
st.markdown(
    """
    <div style="text-align:center; padding:25px;">
        <h1 style="font-size:42px;">HOTEL FINDER AI</h1>
        <p style="font-size:18px; color:gray;">
            Discover hotels similar to your favorite stay.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

st.subheader("🏨 Find Similar Hotels")

hotel_names = sorted(
    hotel_reviews["Hotel_Name"].dropna().unique()
)

selected_hotel = st.selectbox(
    "Select a hotel",
    hotel_names
)

if st.button(
    "✨ Find Similar Hotels",
    type="primary",
    use_container_width=True
):

    recommendations = recommend_hotels(
        selected_hotel,
        n=5
    )

    st.subheader("Selected Hotel")
    st.write(f"**{selected_hotel}**")

    st.divider()

    st.subheader("✨ Top 5 Similar Hotels")

    for i, row in recommendations.iterrows():

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(f"### {i+1}. {row['Hotel_Name']}")

            with col2:
                st.metric(
                    "Similarity Score",
                    f"{row['Similarity_Score']:.3f}"
                )

    st.divider()

    st.subheader("Recommendation Results")

    st.dataframe(
        recommendations,
        use_container_width=True,
        hide_index=True
    )

st.caption(
    "HOTEL FINDER AI | TF-IDF & Cosine Similarity"
)
