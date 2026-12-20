import tempfile
from pathlib import Path
import cv2
import yt_dlp


def download_video(youtube_url: str, temp_dir: Path) -> Path:
    out_template = str(temp_dir / "%(id)s.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[ext=mp4]/best[ext=mp4]/best",
        "outtmpl": out_template,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=True)
        return Path(ydl.prepare_filename(info))


def extract_frames(
    video_path: Path,
    output_dir: Path,
    video_id: str,
    interval_sec: float = 0.5,
    min_diff: float = 4.0,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_frames = max(1, int(round(fps * interval_sec)))

    saved = 0
    frame_idx = 0
    prev_gray = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step_frames == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (160, 90))

            # Ardışık neredeyse birebir aynı kareleri atla
            if prev_gray is not None:
                diff = float(cv2.absdiff(gray_small, prev_gray).mean())
                if diff < min_diff:
                    frame_idx += 1
                    continue

            prev_gray = gray_small
            saved += 1
            out_file = output_dir / f"{video_id}_frame_{saved:05d}.jpg"
            cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        frame_idx += 1

    cap.release()
    return saved


def process_youtube_links(
    links: list[str],
    output_folder: str = "images",
    interval_sec: float = 0.5,
) -> None:
    out_dir = Path(output_folder)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, raw in enumerate(links, 1):
            url = raw.strip()
            if not url or url.startswith("#"):
                continue

            print(f"[{idx}] Video indiriliyor: {url}")
            try:
                video_path = download_video(url, tmp_dir)
                count = extract_frames(
                    video_path=video_path,
                    output_dir=out_dir,
                    video_id=video_path.stem,
                    interval_sec=interval_sec,
                )
                print(f"  -> {count} kare kaydedildi ({out_dir})")
            except Exception as e:
                print(f"  [HATA] {url}: {e}")


if __name__ == "__main__":
    links_file = Path("links.txt")
    if links_file.exists():
        links = links_file.read_text(encoding="utf-8").splitlines()
    else:
        #Görsellerini kaydetmek istediğimiz videoların linklerini buraya yapıştırıyoruz.
        links = [
            "BURAYA LİNK EKLEYİN",
        ]

    # interval_sec=0.5  her yarım saniyede bir kare dener
    process_youtube_links(links, output_folder="images/", interval_sec=0.5)