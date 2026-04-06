import cv2
import numpy as np
import os

# Paths
folder = r"C:\Users\dell\Desktop\video-quality-analysis"
input_path = os.path.join(folder, "data", "input.mp4")
results_path = os.path.join(folder, "results")
os.makedirs(results_path, exist_ok=True)

# Load video
cap = cv2.VideoCapture(input_path)
fps = int(cap.get(5))
w = int(cap.get(3))
h = int(cap.get(4))
size = (w, h)
codec = cv2.VideoWriter_fourcc(*'mp4v')

# Output files
outputs = {
    "Low": os.path.join(results_path, "low.mp4"),
    "Medium": os.path.join(results_path, "med.mp4"),
    "High": os.path.join(results_path, "high.mp4")
}

writers = {
    "Low": cv2.VideoWriter(outputs["Low"], codec, fps, size),
    "Medium": cv2.VideoWriter(outputs["Medium"], codec, fps, size),
    "High": cv2.VideoWriter(outputs["High"], codec, fps, size)
}

print("Processing video...")

# Processing loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    low = cv2.resize(cv2.resize(frame, (w//4, h//4)), size)
    med = cv2.GaussianBlur(frame, (15, 15), 0)
    high = cv2.GaussianBlur(frame, (3, 3), 0)

    writers["Low"].write(low)
    writers["Medium"].write(med)
    writers["High"].write(high)

cap.release()
for wri in writers.values():
    wri.release()

# ANALYSIS FUNCTION
def calculate_psnr(original, compressed):
    cap1 = cv2.VideoCapture(original)
    cap2 = cv2.VideoCapture(compressed)
    scores = []

    while True:
        r1, f1 = cap1.read()
        r2, f2 = cap2.read()
        if not (r1 and r2):
            break

        mse = np.mean((f1.astype(float) - f2.astype(float)) ** 2)
        if mse == 0:
            scores.append(100)
        else:
            scores.append(20 * np.log10(255 / np.sqrt(mse)))

    cap1.release()
    cap2.release()

    return np.mean(scores)

# Results
sizes = {
    "Original": os.path.getsize(input_path) / 1e6
}

psnr_results = {}

print("\n📊 RESULTS:")

for name, path in outputs.items():
    size = os.path.getsize(path) / 1e6
    psnr = calculate_psnr(input_path, path)

    sizes[name] = size
    psnr_results[name] = psnr

    print(f"{name}: {size:.2f} MB | PSNR: {psnr:.2f} dB")

# Compression ratios
original_size = sizes["Original"]

print("\n📈 Compression Ratios:")
for name in ["Low", "Medium", "High"]:
    ratio = original_size / sizes[name]
    print(f"{name}: {ratio:.2f}x")

print("\n✅ Finished!")