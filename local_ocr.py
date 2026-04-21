import argparse
import os
import json
from datetime import datetime
from manga_engine import MangaOcrEngine

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--page_id", default="page_01")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: Image {args.image} not found.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("output", f"{timestamp}_local")
    os.makedirs(output_dir, exist_ok=True)

    print("Initializing MangaOcrEngine...")
    engine = MangaOcrEngine()

    print(f"Processing image: {args.image}...")
    cleaned_img, metadata_list, _ = engine.process(args.image)

    output_img_path = os.path.join(output_dir, "cleaned_image.jpg")
    cleaned_img.save(output_img_path)
    print(f"Cleaned image saved to: {output_img_path}")

    final_metadata = {
        "page_id": args.page_id,
        "bubbles": metadata_list
    }
    
    output_json_path = os.path.join(output_dir, "original_metadata.json")
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(final_metadata, f, ensure_ascii=False, indent=4)
        
    print(f"Metadata saved to: {output_json_path}")
    print("Pipeline execution completed.")

if __name__ == "__main__":
    main()