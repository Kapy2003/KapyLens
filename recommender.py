import csv
import difflib
from pathlib import Path
import numpy as np


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat, dtype=mat.dtype), where=norms != 0)


def load_csv_data(data_dir: str | Path = "data"):
    base = Path(data_dir)
    with (base / "movies.csv").open(newline="", encoding="utf-8") as f:
        movies = [(int(r["movieId"]), r["title"], r["genres"]) for r in csv.DictReader(f)]
    with (base / "ratings.csv").open(newline="", encoding="utf-8") as f:
        ratings = [(int(r["userId"]), int(r["movieId"]), float(r["rating"])) for r in csv.DictReader(f)]
    return movies, ratings


class MovieRecommender:
    """Content-based (TF-IDF genres) and item-based collaborative movie recommender."""

    def __init__(self, movies: list[tuple[int, str, str]], ratings: list[tuple[int, int, float]]):
        self.movie_ids = [m[0] for m in movies]
        self.id_to_idx = {mid: i for i, mid in enumerate(self.movie_ids)}
        self.titles = [m[1] for m in movies]
        self.genres_str = [m[2] for m in movies]

        # Content-based model: TF-IDF weighted genre vectors
        parsed = [
            [g for g in g_str.split("|") if g and g != "(no genres listed)"]
            for g_str in self.genres_str
        ]
        self.genres = sorted({g for gs in parsed for g in gs})
        genre_idx = {g: j for j, g in enumerate(self.genres)}

        g_mat = np.zeros((len(movies), len(self.genres)), dtype=np.float32)
        for i, gs in enumerate(parsed):
            for g in gs:
                g_mat[i, genre_idx[g]] = 1.0

        df = g_mat.sum(axis=0)
        self.idf = np.log((len(movies) + 1) / (df + 1)) + 1.0
        self.genre_normed = _normalize_rows(g_mat * self.idf)

        # Collaborative filtering model: user-mean centered item-item cosine similarity
        self.user_ratings: dict[int, dict[int, float]] = {}
        for uid, mid, rating in ratings:
            if mid in self.id_to_idx:
                self.user_ratings.setdefault(uid, {})[mid] = rating

        user_ids = sorted(self.user_ratings)
        u_to_idx = {uid: i for i, uid in enumerate(user_ids)}
        r_mat = np.zeros((len(user_ids), len(movies)), dtype=np.float32)
        for uid, rated in self.user_ratings.items():
            u_i = u_to_idx[uid]
            for mid, rating in rated.items():
                r_mat[u_i, self.id_to_idx[mid]] = rating

        mask = r_mat > 0
        all_ratings = r_mat[mask]
        self.global_mean = float(all_ratings.mean()) if all_ratings.size else 3.0

        self.item_counts = mask.sum(axis=0)
        # Bayesian smoothing prevents rare 1-vote 5.0 movies from outranking popular classics
        self.movie_means = (r_mat.sum(axis=0) + 5.0 * self.global_mean) / (self.item_counts + 5.0)

        user_counts = mask.sum(axis=1, keepdims=True)
        user_means = np.divide(
            r_mat.sum(axis=1, keepdims=True),
            user_counts,
            out=np.zeros((len(user_ids), 1), dtype=np.float32),
            where=user_counts > 0,
        )
        r_centered = np.where(mask, r_mat - user_means, np.float32(0.0))
        item_normed = _normalize_rows(r_centered.T)
        mask_f = mask.astype(np.float32)
        co_counts = mask_f.T @ mask_f
        # Dense similarity matrix works well up to ~10k movies; use sparse/ANN beyond that.
        self.item_sim = (item_normed @ item_normed.T) * (co_counts / (co_counts + np.float32(5.0)))
        np.fill_diagonal(self.item_sim, 0.0)

    @classmethod
    def from_csv(cls, data_dir: str | Path = "data") -> "MovieRecommender":
        movies, ratings = load_csv_data(data_dir)
        return cls(movies, ratings)

    def find_movie(self, query: str) -> int:
        q = query.strip().lower()
        if not q:
            raise ValueError("Movie title cannot be empty.")

        clean = [t.lower().split(" (")[0] for t in self.titles]
        for i, (title, short) in enumerate(zip(self.titles, clean)):
            if title.lower() == q or short == q:
                return i

        matches = [i for i, title in enumerate(self.titles) if q in title.lower()]
        if matches:
            return max(matches, key=lambda i: int(self.item_counts[i]))

        close = difflib.get_close_matches(q, set(clean), n=3, cutoff=0.6)
        if close:
            suggestions = ", ".join(self.titles[clean.index(c)] for c in close)
            raise ValueError(f"No movie matching '{query}'. Did you mean: {suggestions}?")
        raise ValueError(f"No movie matching '{query}' (MovieLens dataset covers 1902-2018; try genres for newer titles).")

    def _rank_content(self, scores: np.ndarray, top_n: int, exclude_idx: int | None = None):
        pop_tiebreak = np.float32(1e-4) * (self.item_counts / max(1.0, float(self.item_counts.max())))
        ranked = scores + pop_tiebreak
        if exclude_idx is not None:
            ranked[exclude_idx] = -1.0
        top_idx = np.argsort(ranked)[::-1][:top_n]
        return [
            (self.movie_ids[i], self.titles[i], self.genres_str[i], float(scores[i]))
            for i in top_idx
        ]

    def recommend_similar(self, query: str, top_n: int = 5):
        idx = self.find_movie(query)
        scores = self.genre_normed @ self.genre_normed[idx]
        return self.titles[idx], self._rank_content(scores, top_n, exclude_idx=idx)

    def recommend_by_genres(self, genres: str | list[str], top_n: int = 5):
        raw = genres.replace("|", ",").split(",") if isinstance(genres, str) else genres
        wanted = [g.strip().lower() for g in raw if g.strip()]
        genre_lookup = {g.lower(): j for j, g in enumerate(self.genres)}

        q_vec = np.zeros(len(self.genres), dtype=np.float32)
        for g in wanted:
            if g in genre_lookup:
                q_vec[genre_lookup[g]] = self.idf[genre_lookup[g]]

        if not np.any(q_vec):
            raise ValueError(f"No matching genres. Available: {', '.join(self.genres)}")

        q_norm = q_vec / np.linalg.norm(q_vec)
        scores = self.genre_normed @ q_norm
        return self._rank_content(scores, top_n)

    def predict_rating(self, rated: dict[int, float], movie_idx: int, k: int = 15) -> float | None:
        pairs = [(self.id_to_idx[mid], r) for mid, r in rated.items() if mid in self.id_to_idx]
        if not pairs:
            return None

        j_idx = np.array([p[0] for p in pairs])
        j_ratings = np.array([p[1] for p in pairs], dtype=np.float32)
        sims = self.item_sim[movie_idx, j_idx]
        active = np.abs(sims) > 1e-6
        if not np.any(active):
            return None

        act_sims = sims[active]
        act_idx = j_idx[active]
        act_ratings = j_ratings[active]
        if len(act_sims) > k:
            best = np.argsort(np.abs(act_sims))[::-1][:k]
            act_sims, act_idx, act_ratings = act_sims[best], act_idx[best], act_ratings[best]

        pred = self.movie_means[movie_idx] + np.sum(
            act_sims * (act_ratings - self.movie_means[act_idx])
        ) / (np.sum(np.abs(act_sims)) + 0.5)
        return float(np.clip(pred, 1.0, 5.0))

    def recommend_for_ratings(self, rated: dict[int, float], top_n: int = 5):
        if not rated:
            raise ValueError("Provide at least one movie rating.")

        min_ratings = min(15, max(1, len(self.user_ratings) // 10))
        candidates = []
        for idx, mid in enumerate(self.movie_ids):
            if mid in rated or self.item_counts[idx] < min_ratings:
                continue
            pred = self.predict_rating(rated, idx)
            if pred is not None:
                candidates.append((pred, int(self.item_counts[idx]), idx))

        candidates.sort(reverse=True)
        if candidates:
            return [
                (self.movie_ids[idx], self.titles[idx], self.genres_str[idx], pred)
                for pred, _, idx in candidates[:top_n]
            ]

        # Cold-start hybrid fallback when rated titles have no co-ratings in ratings.csv
        profile = np.zeros(len(self.genres), dtype=np.float32)
        for mid, rating in rated.items():
            if mid in self.id_to_idx:
                profile += np.float32(rating - 2.5) * self.genre_normed[self.id_to_idx[mid]]
        norm = np.linalg.norm(profile)
        if norm == 0:
            return []
        ranked = self._rank_content(self.genre_normed @ (profile / norm), top_n + len(rated))
        return [
            (mid, title, genres, float(np.clip(3.0 + 2.0 * score, 1.0, 5.0)))
            for mid, title, genres, score in ranked
            if mid not in rated
        ][:top_n]

    def recommend_for_user(self, user_id: int, top_n: int = 5):
        if user_id not in self.user_ratings:
            raise ValueError(f"Unknown user ID {user_id}.")
        return self.recommend_for_ratings(self.user_ratings[user_id], top_n=top_n)


def evaluate_rmse(data_dir: str | Path = "data", test_ratio: float = 0.2, seed: int = 42):
    movies, ratings = load_csv_data(data_dir)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ratings))
    split = int(len(ratings) * (1 - test_ratio))
    train = [ratings[i] for i in idx[:split]]
    test = [ratings[i] for i in idx[split:]]

    rec = MovieRecommender(movies, train)
    errors = []
    for uid, mid, actual in test:
        if uid not in rec.user_ratings or mid not in rec.id_to_idx:
            continue
        m_idx = rec.id_to_idx[mid]
        pred = rec.predict_rating(rec.user_ratings[uid], m_idx)
        if pred is None:
            pred = float(rec.movie_means[m_idx])
        errors.append((pred - actual) ** 2)

    return float(np.sqrt(np.mean(errors))), len(errors)


if __name__ == "__main__":
    rec = MovieRecommender.from_csv("data")
    assert len(rec.titles) > 0 and len(rec.user_ratings) > 0

    top_idx = np.argsort(rec.item_counts)[::-1]
    seed_i = int(top_idx[0])
    seed_title = rec.titles[seed_i]
    seed_genres = [g for g in rec.genres_str[seed_i].split("|") if g and g != "(no genres listed)"][:2]

    matched, sim_recs = rec.recommend_similar(seed_title)
    assert matched == seed_title and len(sim_recs) == 5
    assert all(t != matched for _, t, _, _ in sim_recs)

    genre_recs = rec.recommend_by_genres(seed_genres)
    assert len(genre_recs) == 5 and all(any(g in gs for g in seed_genres) for _, _, gs, _ in genre_recs)

    uid = next(iter(rec.user_ratings))
    u_recs = rec.recommend_for_user(uid)
    assert len(u_recs) == 5 and all(m not in rec.user_ratings[uid] and 1.0 <= s <= 5.0 for m, _, _, s in u_recs)

    sample_rated = {rec.movie_ids[int(top_idx[0])]: 5.0, rec.movie_ids[int(top_idx[1])]: 4.5}
    c_recs = rec.recommend_for_ratings(sample_rated)
    assert len(c_recs) == 5 and all(m not in sample_rated for m, _, _, _ in c_recs)

    cold = [i for i, c in enumerate(rec.item_counts) if c == 0]
    if cold:
        cold_recs = rec.recommend_for_ratings({rec.movie_ids[cold[0]]: 5.0})
        assert len(cold_recs) == 5 and cold_recs[0][0] != rec.movie_ids[cold[0]]

    rmse, count = evaluate_rmse()
    assert count > 0 and 0.0 < rmse < 2.0

    short = seed_title.split(" (")[0]
    typo = short[: len(short) // 2] + "z" + short[len(short) // 2 + 1 :]
    try:
        rec.find_movie(typo)
        raise AssertionError("Expected ValueError for typo")
    except ValueError as err:
        assert seed_title in str(err)

    print(f"All checks passed! ({len(rec.titles)} movies, hold-out RMSE={rmse:.3f}, n={count})")
