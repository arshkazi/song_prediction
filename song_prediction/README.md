User Input (10 Songs) ] 
          │
          ▼
┌──────────────────────────┐
│  1. Recommendation Engine│  (Kaggle Dataset + Cosine Similarity / KNN)
└─────────┬────────────────┘
          │ (Outputs recommended song titles + artists)
          ▼
┌──────────────────────────┐
│  2. Link Fetcher Engine  │  (Spotify API & Apple Music iTunes API)
└─────────┬────────────────┘
          │ (Attaches Spotify & Apple Music URLs)
          ▼
┌──────────────────────────┐
│  3. Download Scraper     │  (yt-dlp audio extraction)
└─────────┬────────────────┘
          │
          ▼
[ Final Output delivered via Chatbot UI ]