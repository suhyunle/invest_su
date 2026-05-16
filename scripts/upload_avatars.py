"""
One-time script: uploads F1 driver avatars to Supabase Storage (public bucket)
and prints the public URLs to paste into slack_notifier.py.

Usage:
    python scripts/upload_avatars.py <service_role_key>
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

SUPABASE_URL = "https://iuowttjkarecladizxxc.supabase.co"
BUCKET = "avatars"
IMAGES_DIR = Path(__file__).parent.parent / "images"

AVATARS = {
    "leclerc.jpeg":   IMAGES_DIR / "르끌레르.jpeg",
    "antonelli.jpeg": IMAGES_DIR / "키미.jpeg",
    "piastri.jpeg":   IMAGES_DIR / "오스카.jpeg",
    "verstappen.jpeg": IMAGES_DIR / "막스.jpeg",
}


def main(service_role_key: str) -> None:
    headers = {
        "Authorization": f"Bearer {service_role_key}",
        "apikey": service_role_key,
    }

    with httpx.Client(base_url=SUPABASE_URL, headers=headers, timeout=30) as client:
        # 1. Create public bucket (idempotent)
        resp = client.post(
            "/storage/v1/bucket",
            json={"id": BUCKET, "name": BUCKET, "public": True},
        )
        if resp.status_code not in (200, 201, 409):  # 409 = already exists
            print(f"Bucket create failed: {resp.status_code} {resp.text}")
            sys.exit(1)
        print(f"Bucket '{BUCKET}' ready.")

        # 2. Upload each image
        print("\nUploading avatars...\n")
        for filename, filepath in AVATARS.items():
            if not filepath.exists():
                print(f"  ⚠️  File not found: {filepath}")
                continue

            data = filepath.read_bytes()
            upload_resp = client.put(
                f"/storage/v1/object/{BUCKET}/{filename}",
                content=data,
                headers={"Content-Type": "image/jpeg", "x-upsert": "true"},
            )
            if upload_resp.status_code in (200, 201):
                public_url = f"{SUPABASE_URL}/storage/v1/object/public/{BUCKET}/{filename}"
                print(f"  ✅  {filename}")
                print(f"      {public_url}\n")
            else:
                print(f"  ❌  {filename}: {upload_resp.status_code} {upload_resp.text}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/upload_avatars.py <supabase_service_role_key>")
        sys.exit(1)
    main(sys.argv[1])
