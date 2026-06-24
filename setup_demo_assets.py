"""
Generates demo images and videos in the assets/ folder.
Run once before ingest_content.py.

    python setup_demo_assets.py
"""

import os
from pathlib import Path

IMAGES_DIR = Path("assets/images")
VIDEOS_DIR = Path("assets/videos")


# ── Images via PIL ──────────────────────────────────────────────────────────

def create_images():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Pillow not installed: pip install Pillow")
        return

    specs = [
        {
            "filename": "earth_from_space.jpg",
            "bg": (5, 5, 20),
            "circle_color": (30, 80, 180),
            "accent": (100, 160, 255),
            "label": "Earth from Space",
            "sublabel": "A pale blue dot — our home planet",
        },
        {
            "filename": "neural_network_ai.jpg",
            "bg": (10, 5, 25),
            "circle_color": (80, 30, 180),
            "accent": (160, 100, 255),
            "label": "Neural Network",
            "sublabel": "Deep learning architecture visualization",
        },
        {
            "filename": "solar_energy_farm.jpg",
            "bg": (5, 20, 5),
            "circle_color": (180, 120, 0),
            "accent": (255, 200, 50),
            "label": "Solar Energy Farm",
            "sublabel": "Renewable photovoltaic power generation",
        },
    ]

    for spec in specs:
        width, height = 640, 480
        img = Image.new("RGB", (width, height), spec["bg"])
        draw = ImageDraw.Draw(img)

        # Background gradient effect (horizontal bands)
        for y in range(height):
            ratio = y / height
            r = int(spec["bg"][0] + ratio * 20)
            g = int(spec["bg"][1] + ratio * 15)
            b = int(spec["bg"][2] + ratio * 30)
            draw.line([(0, y), (width, y)], fill=(min(r,255), min(g,255), min(b,255)))

        # Main circle
        cx, cy, radius = width // 2, height // 2 - 30, 130
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=spec["circle_color"],
        )

        # Inner circle highlight
        r2 = radius * 2 // 3
        draw.ellipse(
            [cx - r2 + 20, cy - r2 - 20, cx + 20, cy - 20],
            fill=tuple(min(c + 60, 255) for c in spec["circle_color"]),
        )

        # Decorative dots
        import random
        random.seed(42)
        for _ in range(60):
            x = random.randint(0, width)
            y = random.randint(0, height)
            size = random.randint(1, 3)
            draw.ellipse([x, y, x+size, y+size], fill=(200, 200, 255))

        # Label box
        box_y = height - 100
        draw.rectangle([0, box_y, width, height], fill=(0, 0, 0, 180))
        draw.rectangle([0, box_y, width, box_y + 3], fill=spec["accent"])

        # Text (use default font — no external font dependency)
        draw.text((20, box_y + 12), spec["label"], fill=spec["accent"])
        draw.text((20, box_y + 40), spec["sublabel"], fill=(180, 180, 180))

        out_path = IMAGES_DIR / spec["filename"]
        img.save(str(out_path), "JPEG", quality=90)
        print(f"  Created image: {spec['filename']}")


# ── Videos via moviepy ──────────────────────────────────────────────────────

def create_videos():
    try:
        from moviepy import ColorClip
    except ImportError:
        print("moviepy not installed: pip install moviepy")
        return

    specs = [
        {"filename": "ai_introduction.mp4",   "color": [20, 30, 120],  "duration": 6},
        {"filename": "space_journey.mp4",      "color": [10, 10,  60],  "duration": 6},
        {"filename": "green_energy_future.mp4","color": [10, 80,  30],  "duration": 6},
    ]

    for spec in specs:
        clip = ColorClip(size=(320, 240), color=spec["color"], duration=spec["duration"])
        out_path = str(VIDEOS_DIR / spec["filename"])
        clip.write_videofile(out_path, fps=4, logger=None, codec="libx264",
                             audio=False)
        print(f"  Created video: {spec['filename']}")


if __name__ == "__main__":
    print("Generating demo image assets...")
    create_images()
    print("\nGenerating demo video assets...")
    create_videos()
    print("\nDone! Assets are ready in assets/images/ and assets/videos/")
    print("Now run: python ingest_content.py")
