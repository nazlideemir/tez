#!/usr/bin/env python3
"""Yeni başlayanlar için tek tıklamalık eCorner bot başlatıcısı."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from collect_ecorner import is_episode_url, main


def run() -> int:
    print("\nStanford eCorner tez botu")
    print("=" * 28)
    print("Bölüm bağlantısını aşağıya yapıştırın.")
    print("Bağlantı şu şekilde başlamalıdır:")
    print("https://stvp.stanford.edu/av/...")

    while True:
        url = input("\neCorner bağlantısı: ").strip()
        if is_episode_url(url):
            break
        print("Bu bağlantı uygun görünmüyor. /av/ ile başlayan bölüm sayfasını kullanın.")

    contact = input("Üniversite e-postanız (boş bırakabilirsiniz): ").strip()
    if not contact:
        contact = "non-commercial academic thesis research"

    project_root = Path(__file__).resolve().parents[1]
    run_name = datetime.now().strftime("ecorner_%Y%m%d_%H%M%S")
    output_dir = project_root / "outputs" / run_name

    print("\nBot başlatılıyor.")
    print("Stanford kuralı nedeniyle yaklaşık 30 saniye beklemesi normaldir.")
    print(f"Çıktı klasörü: {output_dir}\n")

    return main(
        [
            "--url",
            url,
            "--download-allowed-transcripts",
            "--contact",
            contact,
            "--output-dir",
            str(output_dir),
        ]
    )


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except KeyboardInterrupt:
        print("\nİşlem kullanıcı tarafından durduruldu.")
        raise SystemExit(130)
