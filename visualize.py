import argparse
import json
import cv2
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="input/DLRAW.TO_0002.jpg")
    parser.add_argument("--metadata", default="output/20260421_201513/original_metadata.json")
    parser.add_argument("--output", default="visualized_output.jpg")
    args = parser.parse_args()

    with open(args.metadata, "r", encoding="utf-8") as f:
        data = json.load(f)

    img = cv2.imread(args.image)
    if img is None:
        raise ValueError("Could not read the image file.")

    for bubble in data.get("bubbles", []):
        b_id = bubble.get("id")
        box = bubble.get("box")
        
        if box and len(box) == 4:
            x, y, w, h = box            
            
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
            
            text = f"#{b_id}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2
            
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            cv2.rectangle(img, (x, y - text_height - 10), (x + text_width, y), (0, 0, 255), -1)
            cv2.putText(img, text, (x, y - 5), font, font_scale, (255, 255, 255), thickness)

    output_dir = "visualize"
    os.makedirs(output_dir, exist_ok=True)

    output_path = f"{output_dir}/{args.image.split('.')[0].split('/')[1]}_{args.output}"
    cv2.imwrite(output_path, img)
    print(f"Visualized image saved to: {output_path}")

if __name__ == "__main__":
    main()