"""Download the Fall 2026 mango batch (University of Alabama lab; day-0 and cut-day photos, flesh grids) from Drive.

24 mangoes, each photographed from three views on photo day 0 (2026-11-03) and again on the day it was cut (photo
days 0, 2, 4, 6, 8; 3 fruit per day, the last 12 on day 8), then its flesh measured (firmness, Brix, L*a*b* on a
7 x 7 grid). Writes

    data/mango_fall/photos/<YYYYMMDD>/M<NN>_D<day>_<view>.JPG
    data/mango_fall/Mango_Raw_Data_ID1-24.xlsx

Folder listings come from Drive's embedded folder view (the normal page lazy-loads only ~50 files). Resumable: files
already on disk are skipped. Run inside a SLURM job (``bash run_umiacs.sh exp mango-firmness data``).
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.request
from pathlib import Path

SESSIONS = {  # Drive folder ids of "Mango pictures_<date>" (shared folder 1PmOXc5M0mfGwbaLtkXopPCyPktGrb-Al)
    "20261103": "1vnxMIzA0ccZ7JD--XhbKzU6Z1mnMDBFF",
    "20261105": "1K7BINReMCLcyO4jZs02A8QeSOlC9HQe_",
    "20261107": "1Hy2yzCDbzTWb_GGcSI_RIDxeihSg2Z9l",
    "20261109": "1_vgY9QYGMVj7PPQ7H9WNQQqGfEsa5Fdu",
    "20261111": "1WTXDn0en4ELUoJKVKdFKuIIjwvqOsLm9",
}
RAW_XLSX = ("1KqmaJEhpqH6FtAPuWBY3lcFqJkLOyX0R", "Mango_Raw_Data_ID1-24.xlsx")
PHOTO = re.compile(r"^M\d{2}_D\d+_\d\.(?:JPG|jpg|jpeg|JPEG)$")
UA = {"User-Agent": "ripen-data-download"}


def fetch(url: str) -> bytes:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except OSError:
            time.sleep(2**attempt)
    raise RuntimeError(f"could not fetch {url}")


def listing(folder_id: str) -> list[tuple[str, str]]:
    """``(file id, name)`` of every entry in a public Drive folder."""
    html = fetch(f"https://drive.google.com/embeddedfolderview?id={folder_id}").decode("utf-8", "ignore")
    return re.findall(r'id="entry-(1[A-Za-z0-9_-]{20,})".*?class="flip-entry-title">([^<]+)<', html, flags=re.S)


def download(file_id: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    data = fetch(f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t")
    if data[:15].lower().startswith(b"<!doctype html"):
        raise RuntimeError(f"{dest.name}: Drive returned a web page, not the file")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/mango_fall")
    a = ap.parse_args()
    root = Path(a.root)
    download(RAW_XLSX[0], root / RAW_XLSX[1])
    for session, fid in SESSIONS.items():
        files = [(i, n) for i, n in listing(fid) if PHOTO.match(n)]
        for i, n in files:
            download(i, root / "photos" / session / n)
        print(f"{session}: {len(files)} photos", flush=True)


if __name__ == "__main__":
    main()
