import streamlit as st
import pickle
import pandas as pd
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("clean_movies.csv")
@st.cache_resource
def create_similarity():
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tags']).toarray()
    similarity = cosine_similarity(vectors)
    return similarity

similarity = create_similarity()


def fetch_posters(movie_title):
    url = f'https://omdbapi.com/?t={movie_title}&apikey=a1caa3a3'

    response = requests.get(url)
    data = response.json()

    if data['Response'] == 'True':
        return data['Poster']
    else:
        return "https://via.placeholder.com/300x450?text=No+Image"

def recommend(movie_name):
    movie_index = movies[movies['title'] == movie_name].index[0]
    distances = sorted(list(enumerate(similarity[movie_index])),reverse=True,key = lambda x: x[1])

    recommend_list = []
    recommend_poster = []
    for i in distances[1:6]:
         recommend_list.append(movies.iloc[i[0]].title)
         recommend_poster.append(fetch_posters(movies.iloc[i[0]].title))
    return recommend_list , recommend_poster

st.title("Movie Recommender System")
movie_name = st.selectbox("Enter the name of movie",movies['title'])

if st.button('recommend'):
    movie_list,posters = recommend(movie_name)

    col1,col2,col3,col4,col5 = st.columns(5)

    cols = [col1,col2,col3,col4,col5]

    for i in range(5):
        with cols[i]:
            st.text(movie_list[i])
            st.image(posters[i])
