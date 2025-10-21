# Spotify ML Recommendation System

A machine learning-based music recommendation system that uses Spotify's API to create personalized music suggestions.

## Features

- **Hybrid ML Approach**: Combines K-Means clustering, K-Nearest Neighbors, and Random Forest classification
- **Feature Engineering**: Creates advanced audio feature combinations
- **User Profiling**: Builds personalized taste profiles from listening history
- **Model Persistence**: Save and load trained models

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install spotipy pandas numpy scikit-learn
```

### 2. Spotify API Setup

1. Go to [Spotify Developer Dashboard](https://developer.spotify.com/dashboard)
2. Create a new app or use an existing one
3. Copy your **Client ID** and **Client Secret**
4. Set your **Redirect URI** to `https://example.com/callback` (or update the code)

### 3. Update Credentials

Edit `model.py` and replace the placeholder values:

```python
CLIENT_ID = 'your_actual_client_id_here'
CLIENT_SECRET = 'your_actual_client_secret_here'
REDIRECT_URI = 'https://example.com/callback'  # Must match your app settings
```

## Usage

### Basic Usage

```python
from model import SpotifyMLRecommender

# Initialize with your credentials
recommender = SpotifyMLRecommender(CLIENT_ID, CLIENT_SECRET, REDIRECT_URI)

# Train the complete model
dataset = recommender.train_complete_model()

# Get recommendations
recommendations = recommender.get_recommendations(num_recommendations=20)

# Display results
for i, row in recommendations.head(10).iterrows():
    print(f"{i+1}. {row['name']} by {row['artist']}")
    print(f"   ML Score: {row['ml_score']:.3f}")
```

### Run the Complete Pipeline

```bash
python model.py
```

## How It Works

1. **Data Collection**: Fetches user's top tracks and audio features
2. **Feature Engineering**: Creates advanced feature combinations
3. **Model Training**: Trains multiple ML models (K-Means, KNN, Random Forest)
4. **Hybrid Scoring**: Combines all models for final recommendations
5. **Personalization**: Builds user profile for tailored suggestions

## Model Components

- **K-Means Clustering**: Groups similar tracks
- **K-Nearest Neighbors**: Finds similar tracks based on audio features
- **Random Forest**: Predicts user preferences
- **Feature Engineering**: Creates mood, energy, and acoustic indicators

## Requirements

- Python 3.7+
- Spotify Developer Account
- Internet connection for API calls

## License

MIT License
