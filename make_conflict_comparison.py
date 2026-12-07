from pathlib import Path
import cv2
import numpy as np

source = Path(r"C:\Users\DellUser\Desktop\Alignner-Workspace\alignner_benchmark\results\keypoint-conflict-visuals-20261206-133858")
output = source / "conflict-comparison.jpg"

files = [
    ("View 10 - 144216", "view_10_crop.jpg"),
    ("View 11 - 144217", "view_11_crop.jpg"),
    ("View 37 - 144530", "view_37_crop.jpg"),
    ("View 38 - 144531", "view_38_crop.jpg"),
]

panels = []

for title, filename in files:
    img = cv2.imread(str(source / filename))
    if img is None:
        raise RuntimeError(f"Missing image: {filename}")

    img = cv2.resize(img, (600, 600))
    panel = np.full((650, 600, 3), 245, dtype=np.uint8)
    panel[50:650, :] = img
    cv2.putText(panel, title, (15, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    panels.append(panel)

top = np.hstack(panels[:2])
bottom = np.hstack(panels[2:])
sheet = np.vstack([top, bottom])

cv2.imwrite(str(output), sheet)
print("Comparison sheet:", output)
