import cv2
import os
from detect_grasshoppers import detect_grasshoppers

input_folder = "data/input"
output_folder = "data/output"
os.makedirs(output_folder, exist_ok=True)

total_count = 0
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        path = os.path.join(input_folder, filename)
        original, processed, count = detect_grasshoppers(path)
        total_count += count 
        print(f"{filename}: {count} grasshoppers detected")

        # Resize and show side by side
        original_resized = cv2.resize(original, (500, 400))
        processed_resized = cv2.resize(processed, (500, 400))
        combined = cv2.hconcat([original_resized, processed_resized])

        cv2.imshow(f"{filename} | Count: {count}", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        out_path = os.path.join(output_folder, f"detected_{filename}")
        cv2.imwrite(out_path, processed)

print(f"\n✅ Total grasshoppers detected in folder: {total_count}")
