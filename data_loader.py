import os
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE_DIR, "data")
BATCH_SIZE = 256
NEG_SAMPLES = 4
TEST_SIZE = 0.2
SEED = 42

# Default dataset; can be overridden per call / via MovieLensData(dataset=...)
DEFAULT_DATASET = os.environ.get("DATASET", "ml-100k")

# Canonical MovieLens-100K genre columns (one-hot in u.item)
GENRE_COLS = [
    "unknown", "Action", "Adventure", "Animation", "Children",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western",
]


# ---------------------------------------------------------------------------
# Dataset-aware path helpers
# ---------------------------------------------------------------------------

def dataset_dir(dataset=DEFAULT_DATASET):
    return os.path.join(DATA_ROOT, dataset)


# ---------------------------------------------------------------------------
# Ratings loaders
# ---------------------------------------------------------------------------

def load_ratings(dataset=DEFAULT_DATASET):
    """Load ratings as a DataFrame with columns user_id, item_id, rating, timestamp."""
    d = dataset_dir(dataset)
    if dataset == "ml-100k":
        return pd.read_csv(
            os.path.join(d, "u.data"), sep="\t",
            names=["user_id", "item_id", "rating", "timestamp"],
        )
    if dataset == "ml-1m":
        return pd.read_csv(
            os.path.join(d, "ratings.dat"), sep="::", engine="python",
            names=["user_id", "item_id", "rating", "timestamp"],
            encoding="latin-1",
        )
    raise ValueError(f"Unknown dataset '{dataset}'")


# ---------------------------------------------------------------------------
# Item metadata loaders (normalised output schema across datasets)
# ---------------------------------------------------------------------------

def _extract_year_from_title(title):
    import re
    if not isinstance(title, str):
        return np.nan
    m = re.search(r"\((\d{4})\)\s*$", title.strip())
    return int(m.group(1)) if m else np.nan


def load_items(dataset=DEFAULT_DATASET):
    """
    Return an items DataFrame with a uniform schema across datasets:
        item_id, title, year, age, primary_genre, genres (pipe-separated str)
    plus the ML-100K one-hot genre columns when available.
    """
    d = dataset_dir(dataset)

    if dataset == "ml-100k":
        col_names = [
            "item_id", "title", "release_date", "video_date", "external_url",
        ] + GENRE_COLS
        df = pd.read_csv(
            os.path.join(d, "u.item"), sep="|", encoding="latin-1",
            names=col_names, header=None,
        )
        df["year"] = pd.to_datetime(
            df["release_date"], format="%d-%b-%Y", errors="coerce"
        ).dt.year

        def _primary(row):
            for genre in GENRE_COLS:
                if row[genre] == 1:
                    return genre
            return "unknown"

        df["primary_genre"] = df.apply(_primary, axis=1)
        df["genres"] = df.apply(
            lambda row: "|".join(g for g in GENRE_COLS if row[g] == 1) or "unknown",
            axis=1,
        )
        df["age"] = datetime.now().year - df["year"]
        df["age"] = df["age"].fillna(df["age"].median())

        keep = ["item_id", "title", "year", "age", "primary_genre", "genres"] + GENRE_COLS
        return df[keep]

    if dataset == "ml-1m":
        df = pd.read_csv(
            os.path.join(d, "movies.dat"), sep="::", engine="python",
            names=["item_id", "title", "genres_raw"], encoding="latin-1",
        )
        df["genres"] = df["genres_raw"].apply(
            lambda s: s if isinstance(s, str) and s.strip() else "unknown"
        )
        df["primary_genre"] = df["genres"].apply(lambda s: s.split("|")[0])
        df["year"] = df["title"].apply(_extract_year_from_title)
        df["age"] = datetime.now().year - df["year"]
        median_age = df["age"].median()
        df["age"] = df["age"].fillna(median_age if median_age == median_age else 0.0)

        # Provide the same one-hot genre columns interface (best-effort) so
        # downstream code that references GENRE_COLS does not break.
        for g in GENRE_COLS:
            df[g] = df["genres"].apply(lambda s, gg=g: int(gg in s.split("|")))

        keep = ["item_id", "title", "year", "age", "primary_genre", "genres"] + GENRE_COLS
        return df[keep]

    raise ValueError(f"Unknown dataset '{dataset}'")


def load_users(dataset=DEFAULT_DATASET):
    d = dataset_dir(dataset)
    if dataset == "ml-100k":
        return pd.read_csv(
            os.path.join(d, "u.user"), sep="|",
            names=["user_id", "age", "gender", "occupation", "zip_code"],
        )
    if dataset == "ml-1m":
        return pd.read_csv(
            os.path.join(d, "users.dat"), sep="::", engine="python",
            names=["user_id", "gender", "age", "occupation", "zip_code"],
            encoding="latin-1",
        )
    raise ValueError(f"Unknown dataset '{dataset}'")


# ---------------------------------------------------------------------------
# MovieLensData — dataset-parameterised
# ---------------------------------------------------------------------------

class MovieLensData:
    def __init__(self, dataset=DEFAULT_DATASET):
        self.dataset = dataset
        ratings_df = load_ratings(dataset)
        items_df = load_items(dataset)
        users_df = load_users(dataset)

        sorted_users = sorted(ratings_df["user_id"].unique())
        sorted_items = sorted(ratings_df["item_id"].unique())

        self.user2idx = {user_id: idx for idx, user_id in enumerate(sorted_users)}
        self.item2idx = {item_id: idx for idx, item_id in enumerate(sorted_items)}
        self.idx2item = {idx: item_id for item_id, idx in self.item2idx.items()}
        self.idx2user = {idx: user_id for user_id, idx in self.user2idx.items()}

        self.n_users = len(self.user2idx)
        self.n_items = len(self.item2idx)

        ratings_df["user_idx"] = ratings_df["user_id"].map(self.user2idx)
        ratings_df["item_idx"] = ratings_df["item_id"].map(self.item2idx)
        self.ratings_df = ratings_df

        # Some ml-1m movies.dat rows have no ratings; keep only rated items in index,
        # but items_df may contain extra movies — reindex defensively on access.
        self.items_df = items_df.drop_duplicates("item_id").set_index("item_id")
        self.users_df = users_df.drop_duplicates("user_id").set_index("user_id")

        self.user_history = (
            ratings_df.groupby("user_idx")["item_idx"]
            .apply(set).to_dict()
        )

        self.item_avg_rating = (
            ratings_df.groupby("item_idx")["rating"]
            .mean().to_dict()
        )
        self.item_popularity = (
            ratings_df.groupby("item_idx")["rating"]
            .count().to_dict()
        )
        self.pop_max = max(self.item_popularity.values())

        # Default internal train/val split (used if no canonical holdout is set).
        train_df, val_df = train_test_split(
            ratings_df, test_size=TEST_SIZE, random_state=SEED,
        )
        self.train_df = self._add_negatives(train_df)
        self.val_df = self._add_negatives(val_df)

        total_possible = self.n_users * self.n_items
        sparsity = (1 - len(ratings_df) / total_possible) * 100
        print(f"  Dataset : {dataset}")
        print(f"  Users : {self.n_users}")
        print(f"  Items : {self.n_items}")
        print(f"  Train : {len(self.train_df):,} rows (with negatives)")
        print(f"  Val   : {len(self.val_df):,} rows (with negatives)")
        print(f"  Sparsity : {sparsity:.2f}%")

    def _add_negatives(self, df):
        rng = np.random.default_rng(SEED)
        all_items = set(range(self.n_items))
        rows = []

        for _, row in df.iterrows():
            user = int(row["user_idx"])
            item = int(row["item_idx"])
            rows.append((user, item, 1))
            neg_pool = list(all_items - self.user_history.get(user, set()))
            negs = rng.choice(
                neg_pool,
                size=min(NEG_SAMPLES, len(neg_pool)),
                replace=False,
            )
            for neg_item in negs:
                rows.append((user, int(neg_item), 0))

        return pd.DataFrame(rows, columns=["user_idx", "item_idx", "label"])

    # ------------------------------------------------------------------
    def set_canonical_split(self, train_positives_idx, test_frac=0.1, seed=SEED):
        """
        Rebuild the NCF train/val tensors from a *canonical* train-positive set
        (idx-space), so the NCF never sees evaluation hold-out items.

        train_positives_idx : DataFrame with columns user_idx, item_idx, rating
        test_frac           : fraction of train positives carved out for NCF validation
        """
        train_pos, val_pos = train_test_split(
            train_positives_idx, test_size=test_frac, random_state=seed,
        )
        self.train_df = self._add_negatives(train_pos)
        self.val_df = self._add_negatives(val_pos)
        return self


class InteractionDataset(Dataset):
    def __init__(self, df):
        # copy=True: pandas can hand back a read-only view here, and torch warns
        # that it cannot guarantee safety when wrapping a non-writable array.
        self.users = torch.from_numpy(df["user_idx"].to_numpy(dtype="int64", copy=True))
        self.items = torch.from_numpy(df["item_idx"].to_numpy(dtype="int64", copy=True))
        self.labels = torch.from_numpy(df["label"].to_numpy(dtype="float32", copy=True))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.labels[idx]


def get_dataloaders(data):
    train_ds = InteractionDataset(data.train_df)
    val_ds = InteractionDataset(data.val_df)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    )
    return train_loader, val_loader


if __name__ == "__main__":
    data = MovieLensData()
    train_loader, val_loader = get_dataloaders(data)

    users, items, labels = next(iter(train_loader))
    print(f"\nBatch shapes - users: {users.shape}, items: {items.shape}, "
          f"labels: {labels.shape}")

    print("\n-- Sample items " + "-" * 40)
    sample = data.items_df.head(5)[["title", "year", "age", "primary_genre"]]
    print(sample.to_string())

    print("\n-- Top-5 most popular (by rating count) " + "-" * 20)
    top5 = sorted(data.item_popularity.items(), key=lambda item: -item[1])[:5]
    for idx, count in top5:
        item_id = data.idx2item[idx]
        title = data.items_df.loc[item_id, "title"]
        print(f"  {title:40s}  ratings={count}")
