import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

# Standard audio features available in Spotify datasets
FEATURES = [
    'danceability', 'energy', 'loudness', 'speechiness', 
    'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
]

DEFAULT_PATH = os.path.expanduser(
    "~/.cache/kagglehub/datasets/rodolfofigueroa/spotify-12m-songs/versions/1/tracks_features.csv"
)

class MusicRecommender:
    def __init__(self, dataset_path=DEFAULT_PATH, max_rows=500000):
        """Increased max_rows to 500k to cover significantly more songs."""
        self.dataset_path = dataset_path
        self.max_rows = max_rows
        self.df = None
        self.scaler = StandardScaler()
        self.scaled_features = None
        self.lookup_dict = {}
        self.all_titles = []
        self._load_and_prep_data()

    def _load_and_prep_data(self):
        if not os.path.exists(self.dataset_path):
            fallback_path = "dataset/spotify_songs.csv"
            if os.path.exists(fallback_path):
                self.dataset_path = fallback_path
            else:
                print(f"⚠️ Dataset missing at '{self.dataset_path}'. Please check file path.")
                return

        print(f"⏳ Loading dataset (indexing top {self.max_rows:,} tracks for maximum coverage)...")
        self.df = pd.read_csv(self.dataset_path, nrows=self.max_rows)
        
        self.title_col = 'name' if 'name' in self.df.columns else 'track_name'
        self.artist_col = 'artists' if 'artists' in self.df.columns else 'track_artist'

        # Build clean string representations
        self.df['display_name'] = self.df[self.title_col].astype(str) + ' - ' + self.df[self.artist_col].astype(str)
        self.df['clean_title'] = self.df[self.title_col].astype(str).str.lower().str.strip()
        
        print("⚡ Building search index...")
        self.all_titles = self.df['display_name'].dropna().tolist()
        
        # Build exact match lookup table
        for idx, title in enumerate(self.df['clean_title']):
            if title not in self.lookup_dict:
                self.lookup_dict[title] = idx

        # Scale audio features
        available_features = [f for f in FEATURES if f in self.df.columns]
        print(f"⚙️ Scaling audio features ({len(available_features)} metrics)...")
        self.scaled_features = self.scaler.fit_transform(self.df[available_features].fillna(0))
        print(f"✅ Recommender Engine ready with {len(self.df):,} tracks indexed!")

    def search_songs(self, query, limit=20):
        """Returns dropdown suggestions matching user query as they type."""
        if not query or not isinstance(query, str) or len(query.strip()) < 2:
            return []
        
        q = query.lower().strip()
        # Clean artist prefix if user picks existing "Song - Artist" format
        if ' - ' in q:
            q = q.split(' - ')[0]
            
        matches = [t for t in self.all_titles if q in t.lower()]
        return matches[:limit]

    def find_song_indices(self, song_titles):
        """Gracefully locates row index using exact or partial string matching."""
        if self.df is None:
            return []
            
        matched_indices = []
        for title in song_titles:
            if not title:
                continue
            
            clean_input = title.split(' - ')[0].lower().strip()
            
            # 1. Exact match lookup (Fastest)
            if clean_input in self.lookup_dict:
                matched_indices.append(self.lookup_dict[clean_input])
            else:
                # 2. Graceful Partial match fallback
                match = self.df[self.df['clean_title'].str.contains(clean_input, regex=False, na=False)]
                if not match.empty:
                    matched_indices.append(match.index[0])
                    
        return matched_indices

    def recommend(self, song_titles, top_n=5):
        if self.df is None:
            return None, "Dataset is missing. Check dataset file path."

        matched_indices = self.find_song_indices(song_titles)
        if not matched_indices:
            return None, "None of the entered songs were found in the dataset. Try typing a popular song or artist!"

        # Compute average feature vector across user inputs
        user_vector = np.mean(self.scaled_features[matched_indices], axis=0).reshape(1, -1)
        similarities = cosine_similarity(user_vector, self.scaled_features)[0]
        
        sorted_indices = similarities.argsort()[::-1]
        recommended_indices = [idx for idx in sorted_indices if idx not in matched_indices][:top_n]
        
        return self.df.iloc[recommended_indices], None