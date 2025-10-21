@echo off
echo Installing Spotify ML Recommendation System dependencies...
echo.

echo Installing Python packages...
pip install -r requirements.txt

echo.
echo Installation complete!
echo.
echo Next steps:
echo 1. Get your Spotify API credentials from https://developer.spotify.com/dashboard
echo 2. Update CLIENT_ID and CLIENT_SECRET in model.py
echo 3. Run: python model.py
echo.
pause
