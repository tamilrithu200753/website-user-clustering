import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.figure_factory as ff

st.set_page_config(page_title="Website User Behavior Clustering", layout="wide")

st.title("Website User Behavior Clustering Dashboard")

uploaded_file = st.file_uploader("Upload Website Logs CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.dataframe(df)

    # Encode pages
    le = LabelEncoder()
    df['Page_Encoded'] = le.fit_transform(df['Page_Visited'])

    X = df[['Page_Encoded', 'Time_Spent']]

    # KMeans Clustering
    kmeans = KMeans(n_clusters=4, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X)

    st.subheader("Clustered Data")
    st.dataframe(df)

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.scatter(
            df,
            x='Page_Encoded',
            y='Time_Spent',
            color='Cluster',
            title="Scatter Plot of User Clusters"
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.pie(
            df,
            names='Cluster',
            title="Cluster Distribution"
        )
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fig3 = px.bar(
            df.groupby('Cluster')['Time_Spent'].mean().reset_index(),
            x='Cluster',
            y='Time_Spent',
            title="Average Time Spent per Cluster"
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        fig4 = px.histogram(
            df,
            x='Time_Spent',
            color='Cluster',
            title="Time Spent Histogram"
        )
        st.plotly_chart(fig4, use_container_width=True)

    col5, col6 = st.columns(2)

    with col5:
        fig5 = px.box(
            df,
            x='Cluster',
            y='Time_Spent',
            title="Box Plot of User Time"
        )
        st.plotly_chart(fig5, use_container_width=True)

    with col6:
        heat_data = df[['Page_Encoded', 'Time_Spent']].corr()
        fig6 = ff.create_annotated_heatmap(
            z=heat_data.values,
            x=list(heat_data.columns),
            y=list(heat_data.index)
        )
        st.plotly_chart(fig6, use_container_width=True)

    st.subheader("Cluster Insights")

    for cluster in sorted(df['Cluster'].unique()):
        cluster_data = df[df['Cluster'] == cluster]
        avg_time = cluster_data['Time_Spent'].mean()

        st.write(f"""
        **Cluster {cluster}**
        - Number of Users: {len(cluster_data)}
        - Average Time Spent: {avg_time:.2f} sec
        """)