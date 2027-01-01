import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from data.data_files import data_dir

UCSD_FILE_URLS = {
    "steam_games.json.gz": "https://cseweb.ucsd.edu/~wckang/steam_games.json.gz",
    "australian_users_items.json.gz": "https://mcauleylab.ucsd.edu/public_datasets/data/steam/australian_users_items.json.gz",
    "australian_user_reviews.json.gz": "https://mcauleylab.ucsd.edu/public_datasets/data/steam/australian_user_reviews.json.gz",
}
USER_AGENT = "Mozilla/5.0"
RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)
MAX_ATTEMPTS = 6
BACKOFF_SECONDS = 5


def open_with_retry(url: str, timeout: int):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(MAX_ATTEMPTS):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            if error.code not in RETRYABLE_STATUS_CODES or attempt == MAX_ATTEMPTS - 1:
                raise
        except urllib.error.URLError:
            if attempt == MAX_ATTEMPTS - 1:
                raise
        time.sleep(BACKOFF_SECONDS * 2**attempt)
    raise RuntimeError("unreachable")


def download_file(url: str, destination: Path) -> None:
    partial_path = destination.with_suffix(destination.suffix + ".part")
    with open_with_retry(url, timeout=120) as response, partial_path.open("wb") as file:
        shutil.copyfileobj(response, file)
    partial_path.rename(destination)


def download_ucsd_files() -> None:
    directory = data_dir("raw")
    for filename, url in UCSD_FILE_URLS.items():
        destination = directory / filename
        if destination.exists():
            continue
        print(f"ucsd: downloading {filename}")
        download_file(url, destination)
