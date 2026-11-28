# Movie Recommendation System

A lightweight movie recommender built in Python + NumPy that implements **content-based filtering** (genres) and **item-based collaborative filtering** (user ratings) on the MovieLens `ml-latest-small` dataset (**9,779 movies** including 2019–2026 additions, **100,836 ratings**, **610 users**).

## How It Works

1. **Content-Based Filtering (`recommender.py`)**
   - Encodes each movie's genres with TF-IDF weights so rarer genres carry more weight than common ones like Drama.
   - Computes cosine similarity against normalized genre vectors (breaking exact ties by rating count) to recommend movies similar to a title or a set of preferred genres.

2. **Item-Based Collaborative Filtering (`recommender.py`)**
   - Mean-centers each user's ratings so strict and generous raters are comparable.
   - Applies Bayesian smoothing to movie average ratings and co-rating shrinkage to item-item cosine similarities so obscure 1-vote items do not skew predictions.
   - Predicts ratings for unseen movies from an existing user's history or custom user ratings, with a cold-start genre-profile fallback for unrated 2019–2026 releases.

## Project Files

- `recommender.py` — content-based & collaborative filtering engine + self-check & RMSE evaluation
- `main.py` — interactive CLI, `--demo` output, and `--web` local web server
- `index.html` — zero-dependency browser UI (**By Movie**, **By Genres**, **Rate & Match**; Top 10/20/30/50 results)
- `data/movies.csv`, `data/ratings.csv` — MovieLens `ml-latest-small` dataset plus 37 titles from 2019–2026

## Setup & Run

```bash
pip install -r requirements.txt
python main.py --web
```

Then open `http://127.0.0.1:8000` in your browser.

CLI alternatives:

```bash
python main.py --demo
python main.py
```

Run checks:

```bash
python recommender.py
```

## Sample Output (`python main.py --demo`)

```text
Content-Based | Similar to 'Forrest Gump (1994)'
------------------------------------------------
1. Life Is Beautiful (La Vita è bella) (1997) [Comedy|Drama|Romance|War] (similarity: 1.00)
2. Train of Life (Train de vie) (1998) [Comedy|Drama|Romance|War] (similarity: 1.00)
3. Tiger and the Snow, The (La tigre e la neve) (2005) [Comedy|Drama|Romance|War] (similarity: 1.00)
4. I Served the King of England (Obsluhoval jsem anglického krále) (2006) [Comedy|Drama|Romance|War] (similarity: 1.00)
5. Gone with the Wind (1939) [Drama|Romance|War] (similarity: 0.94)

Content-Based | Genres: Comedy, Drama
-------------------------------------
1. Mrs. Doubtfire (1993) [Comedy|Drama] (similarity: 1.00)
2. Breakfast Club, The (1985) [Comedy|Drama] (similarity: 1.00)
3. Ed Wood (1994) [Comedy|Drama] (similarity: 1.00)
4. Royal Tenenbaums, The (2001) [Comedy|Drama] (similarity: 1.00)
5. Rushmore (1998) [Comedy|Drama] (similarity: 1.00)

Collaborative Filtering | Rated Forrest Gump (1994) (5.0), Shawshank Redemption, The (1994) (4.5)
-------------------------------------------------------------------------------------------------
1. Fight Club (1999) [Action|Crime|Drama|Thriller] (pred rating: 4.45)
2. Godfather, The (1972) [Crime|Drama] (pred rating: 4.44)
3. American History X (1998) [Crime|Drama] (pred rating: 4.44)
4. Schindler's List (1993) [Drama|War] (pred rating: 4.44)
5. Princess Bride, The (1987) [Action|Adventure|Comedy|Fantasy|Romance] (pred rating: 4.43)

Hold-out RMSE (20% split, n=20168): 0.905
```
