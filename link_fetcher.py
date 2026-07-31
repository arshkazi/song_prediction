import urllib.parse

def get_spotify_link(title, artist):
    query = f"{title} {artist}"
    return f"https://open.spotify.com/search/{urllib.parse.quote(query)}"

def get_apple_music_link(title, artist):
    query = f"{title} {artist}"
    return f"https://music.apple.com/us/search?term={urllib.parse.quote(query)}"

def get_download_link(title, artist):
    query = f"{title} {artist} audio"
    return f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"