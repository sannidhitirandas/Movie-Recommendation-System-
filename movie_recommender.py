import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Running script...")

# Load dataset
movies = pd.read_csv("ml-latest-small/movies.csv")

print(movies.head())

# Preprocess genres
movies['genres'] = movies['genres'].str.replace('|', ' ', regex=False)

# Vectorization
cv = CountVectorizer()
matrix = cv.fit_transform(movies['genres'])

# Similarity matrix
similarity = cosine_similarity(matrix)

# Recommendation function
def recommend(movie):
    movie = movie.lower()
    
    matches = movies[movies['title'].str.lower().str.contains(movie, regex=False)]
    
    if matches.empty:
        print("❌ Movie not found")
        return
    
    index = matches.index[0]
    
    distances = list(enumerate(similarity[index]))
    movies_list = sorted(distances, key=lambda x: x[1], reverse=True)[1:6]
    
    print(f"\n🎬 Recommendations for '{movies.iloc[index].title}':\n")
    
    for i in movies_list:
        print("👉", movies.iloc[i[0]].title)


if __name__ == "__main__":
    movie_name = input("🎬 Enter a movie name: ")
    recommend(movie_name)