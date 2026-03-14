 !pip install rasterio numpy matplotlib

from google.colab import files
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import cv2
import re

# === 1. Завантаження всіх .tiff ===
print("📂 Обери свої файли Sentinel-2 True_color (.tiff):")
uploaded = files.upload()
print("✅ Завантажено файли:", list(uploaded.keys()))

def extract_date(filename):
    """Витягує дату у форматі YYYY-MM-DD з назви файла"""
    m = re.search(r"(\d{4})[-_.](\d{2})[-_.](\d{2})", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    else:
        return "unknown"

def water_area_from_rgb_tiff(tiff_path):
    """Обчислення площі води за кольорами (HSV-маска)"""
    with rasterio.open(tiff_path) as src:
        arr = src.read([1, 2, 3])
        img = np.transpose(arr, (1, 2, 0))
        img = cv2.convertScaleAbs(img, alpha=(255.0 / np.max(img)))

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lower_water = np.array([85, 20, 20])
    upper_water = np.array([140, 255, 255])
    mask = cv2.inRange(hsv, lower_water, upper_water)

    area_pixels = np.sum(mask > 0)
    area_ha = area_pixels * 0.01  # 10×10 м = 0.01 га
    return img, mask, area_ha

# === 2. Аналіз усіх завантажених TIFF ===
areas = {}

for name in uploaded.keys():
    date = extract_date(name)
    img, mask, area = water_area_from_rgb_tiff(name)
    areas[date] = area
    print(f"📅 {date}: площа води = {area:.2f} га")

    overlay = img.copy()
    overlay[mask > 0] = [0, 0, 255]  # вода синім
    plt.figure(figsize=(8, 5))
    plt.imshow(overlay)
    plt.title(f"Вода {date}")
    plt.axis('off')
    plt.show()

# === 3. Графік зміни площі води ===
dates = sorted(areas.keys())
values = [areas[d] for d in dates]

plt.figure(figsize=(7,4))
plt.plot(dates, values, marker='o', color='blue', linewidth=2)
plt.title('Зміна площі водної поверхні (га)')
plt.xlabel('Дата')
plt.ylabel('Площа води, га')
plt.grid(True)
plt.show()

# === 4. Таблиця результатів ===
print("\n📊 Таблиця змін площі води:")
for d in dates:
    print(f"{d}: {areas[d]:.2f} га")

for i in range(1, len(dates)):
    diff = values[i] - values[i-1]
    print(f"Зміна {dates[i-1]} → {dates[i]}: {diff:.2f} га")
