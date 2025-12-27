from ultralytics import YOLO

# 加载最小的 YOLOv8 模型（速度最快）
model = YOLO("yolov8n.pt")

# 对图片做目标检测（YOLO 会自动下载示例图片）
results = model("./111.jpg", save = True, show=False)
# print(results[0].boxes)


print("检测完成")
