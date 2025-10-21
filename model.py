import spotipy
from spotipy.oauth2 import SpotifyOAuth
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import NearestNeighbors
import pickle
import warnings
warnings.filterwarnings('ignore')

class SpotifyMLRecommender:
    def __init__(self, client_id, client_secret, redirect_uri):
        """
        Initialize Spotify ML Recommender with API credentials
        """
        self.scope = "user-library-read user-top-read playlist-read-private user-read-recently-played"
        self.sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
            scope=self.scope
        ))
        
        self.scaler = StandardScaler()
        self.kmeans_model = None
        self.knn_model = None
        self.rf_classifier = None
        self.pca_model = None
        self.user_profile = None
        
        # Audio feature columns
        self.audio_features = ['danceability', 'energy', 'loudness', 'speechiness',
                               'acousticness', 'instrumentalness', 'liveness', 
                               'valence', 'tempo', 'key', 'mode', 'duration_ms']
    
    def fetch_user_data(self, limit=50):
        """
        Fetch comprehensive user listening data
        """
        print("Fetching user listening data...")
        
        # Get top tracks (short, medium, long term)
        all_tracks = []
        track_ids_seen = set()
        
        for time_range in ['short_term', 'medium_term', 'long_term']:
            results = self.sp.current_user_top_tracks(limit=limit, time_range=time_range)
            for item in results['items']:
                if item['id'] not in track_ids_seen:
                    track_info = {
                        'id': item['id'],
                        'name': item['name'],
                        'artist': ', '.join([a['name'] for a in item['artists']]),
                        'popularity': item['popularity'],
                        'duration_ms': item['duration_ms'],
                        'uri': item['uri'],
                        'user_liked': 1  # User's top tracks are liked
                    }
                    all_tracks.append(track_info)
                    track_ids_seen.add(item['id'])
        
        return pd.DataFrame(all_tracks)
    
    def get_audio_features_batch(self, track_ids):
        """
        Get audio features for multiple tracks efficiently
        """
        features = []
        
        for i in range(0, len(track_ids), 100):
            batch = track_ids[i:i+100]
            audio_features = self.sp.audio_features(batch)
            
            for feature in audio_features:
                if feature:
                    features.append({
                        'id': feature['id'],
                        'danceability': feature['danceability'],
                        'energy': feature['energy'],
                        'key': feature['key'],
                        'loudness': feature['loudness'],
                        'mode': feature['mode'],
                        'speechiness': feature['speechiness'],
                        'acousticness': feature['acousticness'],
                        'instrumentalness': feature['instrumentalness'],
                        'liveness': feature['liveness'],
                        'valence': feature['valence'],
                        'tempo': feature['tempo'],
                        'duration_ms': feature['duration_ms']
                    })
        
        return pd.DataFrame(features)
    
    def fetch_negative_samples(self, num_samples=100):
        """
        Fetch random tracks as negative samples (not in user's library)
        """
        print("Fetching negative samples...")
        
        # Get popular tracks from various genres as negative samples
        genres = ['pop', 'rock', 'hip-hop', 'classical', 'jazz', 'electronic', 'country']
        negative_tracks = []
        track_ids_seen = set()
        
        samples_per_genre = num_samples // len(genres)
        
        for genre in genres:
            results = self.sp.search(q=f'genre:{genre}', type='track', limit=samples_per_genre)
            for item in results['tracks']['items']:
                if item['id'] not in track_ids_seen:
                    track_info = {
                        'id': item['id'],
                        'name': item['name'],
                        'artist': ', '.join([a['name'] for a in item['artists']]),
                        'popularity': item['popularity'],
                        'duration_ms': item['duration_ms'],
                        'uri': item['uri'],
                        'user_liked': 0  # Negative samples
                    }
                    negative_tracks.append(track_info)
                    track_ids_seen.add(item['id'])
        
        return pd.DataFrame(negative_tracks)
    
    def engineer_features(self, df):
        """
        Create additional engineered features
        """
        # Energy/Valence ratio
        df['energy_valence_ratio'] = df['energy'] / (df['valence'] + 0.001)
        
        # Danceability/Energy combination
        df['dance_energy'] = df['danceability'] * df['energy']
        
        # Acoustic/Electric indicator
        df['acoustic_electric'] = df['acousticness'] - df['energy']
        
        # Mood indicator (valence * energy)
        df['mood_score'] = df['valence'] * df['energy']
        
        # Tempo category (normalized)
        df['tempo_normalized'] = df['tempo'] / 200.0
        
        # Duration in minutes
        df['duration_min'] = df['duration_ms'] / 60000.0
        
        return df
    
    def build_user_profile(self, user_tracks_df):
        """
        Build a user taste profile from their listening history
        """
        print("Building user profile...")
        
        feature_cols = self.audio_features + ['energy_valence_ratio', 'dance_energy', 
                                               'acoustic_electric', 'mood_score']
        
        # Calculate average features
        user_profile = user_tracks_df[feature_cols].mean().to_dict()
        
        # Calculate preferences (weighted by popularity)
        weights = user_tracks_df['popularity'] / user_tracks_df['popularity'].sum()
        weighted_profile = {}
        
        for col in feature_cols:
            weighted_profile[f'{col}_weighted'] = (user_tracks_df[col] * weights).sum()
        
        user_profile.update(weighted_profile)
        self.user_profile = user_profile
        
        return user_profile
    
    def train_clustering_model(self, df, n_clusters=10):
        """
        Train K-Means clustering model to group similar tracks
        """
        print(f"Training K-Means clustering model with {n_clusters} clusters...")
        
        feature_cols = self.audio_features + ['energy_valence_ratio', 'dance_energy', 
                                               'acoustic_electric', 'mood_score']
        
        X = df[feature_cols].values
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply PCA for dimensionality reduction
        self.pca_model = PCA(n_components=8)
        X_pca = self.pca_model.fit_transform(X_scaled)
        
        # K-Means clustering
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = self.kmeans_model.fit_predict(X_pca)
        
        df['cluster'] = clusters
        
        print(f"Clustering complete. Explained variance: {self.pca_model.explained_variance_ratio_.sum():.3f}")
        
        return df
    
    def train_knn_model(self, df, n_neighbors=10):
        """
        Train K-Nearest Neighbors model for similarity-based recommendations
        """
        print(f"Training KNN model with {n_neighbors} neighbors...")
        
        feature_cols = self.audio_features + ['energy_valence_ratio', 'dance_energy', 
                                               'acoustic_electric', 'mood_score']
        
        X = df[feature_cols].values
        X_scaled = self.scaler.transform(X)
        
        self.knn_model = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
        self.knn_model.fit(X_scaled)
        
        print("KNN model trained successfully!")
        
        return self.knn_model
    
    def train_classification_model(self, df):
        """
        Train Random Forest classifier to predict user preferences
        """
        print("Training classification model...")
        
        feature_cols = self.audio_features + ['energy_valence_ratio', 'dance_energy', 
                                               'acoustic_electric', 'mood_score', 'popularity']
        
        X = df[feature_cols].values
        y = df['user_liked'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        self.rf_classifier = RandomForestClassifier(
            n_estimators=100, 
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.rf_classifier.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.rf_classifier.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model Accuracy: {accuracy:.3f}")
        print("\nFeature Importances:")
        feature_importance = sorted(
            zip(feature_cols, self.rf_classifier.feature_importances_),
            key=lambda x: x[1],
            reverse=True
        )
        for feat, imp in feature_importance[:5]:
            print(f"  {feat}: {imp:.3f}")
        
        return self.rf_classifier
    
    def get_recommendations_hybrid(self, candidate_tracks_df, top_n=20):
        """
        Hybrid recommendation system combining multiple ML models
        """
        print("\nGenerating hybrid recommendations...")
        
        feature_cols = self.audio_features + ['energy_valence_ratio', 'dance_energy', 
                                               'acoustic_electric', 'mood_score', 'popularity']
        
        X_candidates = candidate_tracks_df[feature_cols].values
        X_candidates_scaled = self.scaler.transform(X_candidates)
        
        # 1. Classification score (probability of user liking)
        prob_scores = self.rf_classifier.predict_proba(X_candidates_scaled)[:, 1]
        
        # 2. Cluster-based score (distance to user's preferred cluster)
        if self.user_profile and 'preferred_cluster' in self.user_profile:
            X_pca = self.pca_model.transform(X_candidates_scaled)
            cluster_distances = np.linalg.norm(
                X_pca - self.kmeans_model.cluster_centers_[self.user_profile['preferred_cluster']],
                axis=1
            )
            cluster_scores = 1 / (1 + cluster_distances)  # Convert distance to similarity
        else:
            cluster_scores = np.ones(len(candidate_tracks_df))
        
        # 3. KNN similarity score
        distances, indices = self.knn_model.kneighbors(X_candidates_scaled)
        knn_scores = 1 - distances.mean(axis=1)  # Average similarity to nearest neighbors
        
        # Combine scores (weighted average)
        final_scores = (0.5 * prob_scores + 0.3 * cluster_scores + 0.2 * knn_scores)
        
        # Add scores to dataframe
        candidate_tracks_df['ml_score'] = final_scores
        candidate_tracks_df['classification_score'] = prob_scores
        candidate_tracks_df['cluster_score'] = cluster_scores
        candidate_tracks_df['knn_score'] = knn_scores
        
        # Sort by final score
        recommendations = candidate_tracks_df.sort_values('ml_score', ascending=False).head(top_n)
        
        return recommendations
    
    def train_complete_model(self):
        """
        Train the complete ML recommendation system
        """
        print("="*60)
        print("TRAINING SPOTIFY ML RECOMMENDATION SYSTEM")
        print("="*60)
        
        # 1. Fetch user data
        user_tracks_df = self.fetch_user_data(limit=50)
        print(f"\nFetched {len(user_tracks_df)} user tracks")
        
        # 2. Get audio features
        user_track_ids = user_tracks_df['id'].tolist()
        user_features_df = self.get_audio_features_batch(user_track_ids)
        user_data = user_tracks_df.merge(user_features_df, on='id')
        
        # 3. Engineer features
        user_data = self.engineer_features(user_data)
        
        # 4. Fetch negative samples
        negative_df = self.fetch_negative_samples(num_samples=len(user_data))
        negative_ids = negative_df['id'].tolist()
        negative_features_df = self.get_audio_features_batch(negative_ids)
        negative_data = negative_df.merge(negative_features_df, on='id')
        negative_data = self.engineer_features(negative_data)
        
        # 5. Combine positive and negative samples
        full_dataset = pd.concat([user_data, negative_data], ignore_index=True)
        
        print(f"\nTotal dataset size: {len(full_dataset)} tracks")
        print(f"  Positive samples: {len(user_data)}")
        print(f"  Negative samples: {len(negative_data)}")
        
        # 6. Build user profile
        self.build_user_profile(user_data)
        
        # 7. Train clustering model
        full_dataset = self.train_clustering_model(full_dataset, n_clusters=8)
        
        # Find user's preferred cluster
        user_clusters = user_data['cluster'].value_counts()
        self.user_profile['preferred_cluster'] = user_clusters.index[0]
        
        # 8. Train KNN model
        self.train_knn_model(full_dataset, n_neighbors=10)
        
        # 9. Train classification model
        self.train_classification_model(full_dataset)
        
        print("\n" + "="*60)
        print("MODEL TRAINING COMPLETE!")
        print("="*60)
        
        return full_dataset
    
    def get_recommendations(self, num_recommendations=20):
        """
        Get personalized recommendations using trained ML models
        """
        print("\n" + "="*60)
        print("GENERATING RECOMMENDATIONS")
        print("="*60)
        
        # Get seed tracks from user's top tracks
        top_tracks = self.fetch_user_data(limit=5)
        seed_track_ids = top_tracks['id'].tolist()[:5]
        
        # Get Spotify recommendations as candidates
        recommendations = self.sp.recommendations(seed_tracks=seed_track_ids, limit=50)
        
        candidate_tracks = []
        for track in recommendations['tracks']:
            candidate_tracks.append({
                'id': track['id'],
                'name': track['name'],
                'artist': ', '.join([a['name'] for a in track['artists']]),
                'popularity': track['popularity'],
                'duration_ms': track['duration_ms'],
                'uri': track['uri']
            })
        
        candidates_df = pd.DataFrame(candidate_tracks)
        
        # Get audio features
        candidate_ids = candidates_df['id'].tolist()
        candidate_features_df = self.get_audio_features_batch(candidate_ids)
        candidates_df = candidates_df.merge(candidate_features_df, on='id')
        
        # Engineer features
        candidates_df = self.engineer_features(candidates_df)
        
        # Get hybrid recommendations
        final_recommendations = self.get_recommendations_hybrid(candidates_df, top_n=num_recommendations)
        
        return final_recommendations
    
    def save_model(self, filename='spotify_ml_model.pkl'):
        """
        Save trained models to file
        """
        model_data = {
            'scaler': self.scaler,
            'kmeans_model': self.kmeans_model,
            'knn_model': self.knn_model,
            'rf_classifier': self.rf_classifier,
            'pca_model': self.pca_model,
            'user_profile': self.user_profile
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nModel saved to {filename}")
    
    def load_model(self, filename='spotify_ml_model.pkl'):
        """
        Load trained models from file
        """
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        
        self.scaler = model_data['scaler']
        self.kmeans_model = model_data['kmeans_model']
        self.knn_model = model_data['knn_model']
        self.rf_classifier = model_data['rf_classifier']
        self.pca_model = model_data['pca_model']
        self.user_profile = model_data['user_profile']
        
        print(f"Model loaded from {filename}")


# Main execution
if __name__ == "__main__":
    # Spotify API credentials - Replace with your actual credentials
    CLIENT_ID = 'your_client_id_here'  # Get from https://developer.spotify.com/dashboard
    CLIENT_SECRET = 'your_client_secret_here'  # Get from https://developer.spotify.com/dashboard
    REDIRECT_URI = 'https://example.com/callback'  # Must match your Spotify app settings
    
    # Check if credentials are provided
    if CLIENT_ID == 'your_client_id_here' or CLIENT_SECRET == 'your_client_secret_here':
        print("ERROR: Please update the Spotify API credentials in the code!")
        print("1. Go to https://developer.spotify.com/dashboard")
        print("2. Create a new app or use existing one")
        print("3. Copy your Client ID and Client Secret")
        print("4. Update CLIENT_ID and CLIENT_SECRET variables in this file")
        exit(1)
    
    # Initialize recommender
    recommender = SpotifyMLRecommender(CLIENT_ID, CLIENT_SECRET, REDIRECT_URI)
    
    # Train the complete ML model
    dataset = recommender.train_complete_model()
    
    # Get recommendations
    recommendations = recommender.get_recommendations(num_recommendations=20)
    
    print("\n" + "="*60)
    print("TOP RECOMMENDATIONS FOR YOU")
    print("="*60)
    
    for i, row in recommendations.head(10).iterrows():
        print(f"\n{i+1}. {row['name']}")
        print(f"   Artist: {row['artist']}")
        print(f"   ML Score: {row['ml_score']:.3f}")
        print(f"   Classification: {row['classification_score']:.3f} | Cluster: {row['cluster_score']:.3f} | KNN: {row['knn_score']:.3f}")
        print(f"   Popularity: {row['popularity']}")
    
    # Save the trained model
    recommender.save_model('spotify_ml_model.pkl')
    
    print("\n" + "="*60)
    print("RECOMMENDATION SYSTEM READY!")
    print("="*60)