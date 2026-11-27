import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from recommender import MovieRecommender, evaluate_rmse


def _print_recs(header: str, recs, score_label: str) -> None:
    print(f"\n{header}")
    print("-" * len(header))
    if not recs:
        print("No recommendations found.")
        return
    for rank, (_, title, genres, score) in enumerate(recs, 1):
        print(f"{rank}. {title} [{genres}] ({score_label}: {score:.2f})")


def run_demo(rec: MovieRecommender) -> None:
    top_idx = sorted(range(len(rec.titles)), key=lambda i: float(rec.item_counts[i]), reverse=True)[:2]
    seed_title = rec.titles[top_idx[0]]
    seed_genres = [g for g in rec.genres_str[top_idx[0]].split("|") if g and g != "(no genres listed)"][:2]

    matched, sim_recs = rec.recommend_similar(seed_title)
    _print_recs(f"Content-Based | Similar to '{matched}'", sim_recs, "similarity")

    genre_recs = rec.recommend_by_genres(seed_genres)
    _print_recs(f"Content-Based | Genres: {', '.join(seed_genres)}", genre_recs, "similarity")

    uid = next(iter(rec.user_ratings))
    user_recs = rec.recommend_for_user(uid)
    _print_recs(f"Collaborative Filtering | Recommendations for User {uid}", user_recs, "pred rating")

    custom = {rec.movie_ids[top_idx[0]]: 5.0, rec.movie_ids[top_idx[1]]: 4.5}
    custom_recs = rec.recommend_for_ratings(custom)
    label = f"{rec.titles[top_idx[0]]} (5.0), {rec.titles[top_idx[1]]} (4.5)"
    _print_recs(f"Collaborative Filtering | Rated {label}", custom_recs, "pred rating")

    rmse, count = evaluate_rmse()
    print(f"\nHold-out RMSE (20% split, n={count}): {rmse:.3f}")


def _rec_payload(recs, metric: str, heading: str):
    items = [
        {"id": mid, "title": title, "genres": genres.split("|"), "score": round(score, 3)}
        for mid, title, genres, score in recs
    ]
    return {"metric": metric, "heading": heading, "items": items}


def make_handler(rec: MovieRecommender):
    top_idx = sorted(range(len(rec.titles)), key=lambda i: float(rec.item_counts[i]), reverse=True)[:8]
    meta_bytes = json.dumps({
        "movie_count": len(rec.titles),
        "user_count": len(rec.user_ratings),
        "genres": rec.genres,
        "titles": rec.titles,
        "popular": [rec.titles[i] for i in top_idx],
    }).encode("utf-8")
    html_path = Path(__file__).with_name("index.html")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: dict) -> None:
            self._send(code, json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, html_path.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/meta":
                self._send(200, meta_bytes, "application/json; charset=utf-8")
            elif path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self._json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/api/recommend":
                self._json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_000_000:
                    raise ValueError("Invalid request payload size.")
                body = json.loads(self.rfile.read(length))
                mode = body.get("mode")
                top_n = max(1, min(50, int(body.get("limit", 20))))

                if mode == "similar":
                    matched, recs = rec.recommend_similar(body.get("title", ""), top_n=top_n)
                    self._json(200, _rec_payload(recs, "similarity", f"Similar to {matched}"))
                elif mode == "genres":
                    genres = body.get("genres", [])
                    recs = rec.recommend_by_genres(genres, top_n=top_n)
                    label = ", ".join(genres) if isinstance(genres, list) else str(genres)
                    self._json(200, _rec_payload(recs, "similarity", f"Top matches for {label}"))
                elif mode == "rate":
                    rated = {}
                    for entry in body.get("ratings", []):
                        idx = rec.find_movie(entry.get("title", ""))
                        rating = float(entry["rating"])
                        if not 1.0 <= rating <= 5.0:
                            raise ValueError("Rating must be between 1 and 5.")
                        rated[rec.movie_ids[idx]] = rating
                    recs = rec.recommend_for_ratings(rated, top_n=top_n)
                    self._json(200, _rec_payload(recs, "rating", "Personalized Picks"))
                else:
                    raise ValueError("Unsupported mode.")
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
                self._json(400, {"error": str(err)})

        def log_message(self, format, *args) -> None:
            pass

    return Handler


class _WebServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR allows a second process to silently shadow an active port.
    allow_reuse_address = os.name != "nt"


def serve_web(rec: MovieRecommender, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = _WebServer((host, port), make_handler(rec))
    print(f"Serving Movie Recommender at http://{host}:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


def main() -> None:
    rec = MovieRecommender.from_csv("data")
    if "--demo" in sys.argv:
        run_demo(rec)
        return
    if "--web" in sys.argv:
        serve_web(rec)
        return

    print(f"Loaded {len(rec.titles)} movies and {len(rec.user_ratings)} users.")
    while True:
        print(
            "\n1. Similar movies (Content-Based)"
            "\n2. Recommend by genres (Content-Based)"
            "\n3. Recommend for existing user (Collaborative)"
            "\n4. Rate movies yourself (Collaborative)"
            "\n5. Check hold-out RMSE"
            "\n0. Exit"
        )
        choice = input("Choose option: ").strip()
        try:
            if choice == "1":
                query = input("Movie title: ")
                matched, recs = rec.recommend_similar(query)
                _print_recs(f"Movies similar to '{matched}'", recs, "similarity")
            elif choice == "2":
                print(f"Genres: {', '.join(rec.genres)}")
                genres = input("Preferred genres (comma-separated): ")
                recs = rec.recommend_by_genres(genres)
                _print_recs(f"Top matches for [{genres}]", recs, "similarity")
            elif choice == "3":
                uid = int(input(f"User ID ({min(rec.user_ratings)}-{max(rec.user_ratings)}): "))
                recs = rec.recommend_for_user(uid)
                top_liked = sorted(rec.user_ratings[uid].items(), key=lambda x: x[1], reverse=True)[:3]
                liked_str = ", ".join(f"{rec.titles[rec.id_to_idx[m]]} ({r})" for m, r in top_liked)
                print(f"User {uid} favorites: {liked_str}")
                _print_recs(f"Recommended for User {uid}", recs, "pred rating")
            elif choice == "4":
                custom = {}
                print("Enter movie title and rating (1-5). Leave title blank when done.")
                while True:
                    title = input("  Movie title: ").strip()
                    if not title:
                        break
                    idx = rec.find_movie(title)
                    rating = float(input(f"  Your rating for '{rec.titles[idx]}' (1-5): "))
                    if not 1.0 <= rating <= 5.0:
                        raise ValueError("Rating must be between 1 and 5.")
                    custom[rec.movie_ids[idx]] = rating
                recs = rec.recommend_for_ratings(custom)
                _print_recs("Personalized recommendations", recs, "pred rating")
            elif choice == "5":
                rmse, count = evaluate_rmse()
                print(f"\nHold-out RMSE (20% split, n={count}): {rmse:.3f}")
            elif choice == "0":
                break
            else:
                print("Pick a number from 0 to 5.")
        except ValueError as err:
            print(f"Error: {err}")


if __name__ == "__main__":
    main()
