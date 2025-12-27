import cv2
import numpy as np
import os

# os.makedirs("dataset/images/train", exist_ok=True)

for i in range(10):
    img = np.zeros((400, 400, 3), dtype=np.uint8)

    # 随机画一个白色矩形（就是“信号”）
    x1, y1 = np.random.randint(50, 200, size=2)
    x2, y2 = x1 + np.random.randint(50, 150), y1 + np.random.randint(50, 150)
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), -1)

    cv2.imwrite(f"dataset/images/train/img_{i}.png", img)

print("生成完成")
