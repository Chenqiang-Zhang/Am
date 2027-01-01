def build_image_url(appid: str) -> str:
    return f"https://cdn.cloudflare.steamstatic.com/steam/apps/{appid}/header.jpg"


def build_store_url(appid: str) -> str:
    return f"https://store.steampowered.com/app/{appid}/"
