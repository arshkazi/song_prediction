import os
import sys
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from recommender import MusicRecommender
from link_fetcher import get_spotify_link, get_apple_music_link, get_download_link

# Initialize recommender engine
recommender = MusicRecommender()

def autocomplete_search(text):
    """Dynamically updates dropdown choices when user types in the box."""
    if not text or len(text.strip()) < 2:
        return gr.update(choices=[])
    
    matches = recommender.search_songs(text)
    return gr.update(choices=matches)

def process_song_recommendations(*songs):
    """Processes up to 5 inputs and produces recommendations with streaming links."""
    valid_songs = [s.strip() for s in songs if s and isinstance(s, str) and s.strip()]
    
    if len(valid_songs) < 1:
        return "⚠️ Please enter or select at least 1 song!"
    
    rec_df, error = recommender.recommend(valid_songs, top_n=5)
    
    if error:
        return f"⚠️ {error}"
    
    response_md = "### 🎧 Recommended Tracks For You\n\n"
    
    for idx, (_, row) in enumerate(rec_df.iterrows(), 1):
        title = row['name'] if 'name' in row else row.get('track_name', 'Unknown Track')
        artist = row['artists'] if 'artists' in row else row.get('track_artist', 'Unknown Artist')
        
        sp_link = get_spotify_link(title, artist)
        apple_link = get_apple_music_link(title, artist)
        dl_link = get_download_link(title, artist)
        
        response_md += f"**{idx}. {title}** — *{artist}*\n"
        response_md += f"• 🟢 [Spotify]({sp_link}) | 🍎 [Apple Music]({apple_link}) | ⬇️ [Audio Download]({dl_link})\n\n"
    
    return response_md

# Build UI Interface
with gr.Blocks(title="Song Predictor & Recommendation Assistant") as demo:
    gr.Markdown("# 🎵 Song Recommendation Engine")
    gr.Markdown("Type a song title in any box. Pick from suggestions or type your custom title!")
    
    inputs = []
    for i in range(1, 6):
        dd = gr.Dropdown(
            label=f"Song #{i}",
            choices=[],
            allow_custom_value=True,
            interactive=True,
            info="Type at least 2 characters to trigger auto-suggestions..."
        )
        inputs.append(dd)
    
    # Listen to input event (typing) on each dropdown to update choices gracefully
    for dd in inputs:
        dd.input(fn=autocomplete_search, inputs=dd, outputs=dd)

    submit_btn = gr.Button("🚀 Get Recommendations", variant="primary")
    output_display = gr.Markdown()
    
    submit_btn.click(
        fn=process_song_recommendations,
        inputs=inputs,
        outputs=output_display
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)