import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.datasets import FashionMNIST, CocoDetection
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import cv2
import numpy as np
import json


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


transform_cls = T.Compose([T.ToTensor()])
train_ds = FashionMNIST(root="data", train=True, download=True, transform=transform_cls)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)  # 10 classes for FashionMNIST

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model_cls = SimpleCNN().to(device)
optimizer_cls = torch.optim.Adam(model_cls.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)
    optimizer_cls.zero_grad()
    outputs = model_cls(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer_cls.step()

print("Classification training done.")


coco_root = "/Users/evajain/Datasets/COCO/images/train2017"
ann_file = "/Users/evajain/PycharmProjects/PythonProject6/annotations/instances_train2017.json"

transform_det = T.Compose([T.ToTensor()])
dataset_det = CocoDetection(root=coco_root, annFile=ann_file, transform=transform_det)
data_loader_det = DataLoader(dataset_det, batch_size=2, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))

weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model_det = fasterrcnn_resnet50_fpn(weights=weights)
model_det.to(device)
model_det.train()
optimizer_det = torch.optim.SGD([p for p in model_det.parameters() if p.requires_grad],
                                lr=0.005, momentum=0.9, weight_decay=0.0005)

for images, targets in data_loader_det:
    images = [img.to(device) for img in images]
    new_targets = []
    for t_list in targets:
        target_dict = {}
        if len(t_list) > 0:
            boxes = [[x, y, x + w, y + h] for ann in t_list for x, y, w, h in [ann['bbox']]]
            labels = [ann['category_id'] for ann in t_list]
            target_dict['boxes'] = torch.tensor(boxes, dtype=torch.float32).to(device)
            target_dict['labels'] = torch.tensor(labels, dtype=torch.int64).to(device)
        else:
            target_dict['boxes'] = torch.zeros((0, 4), dtype=torch.float32).to(device)
            target_dict['labels'] = torch.zeros((0,), dtype=torch.int64).to(device)
        new_targets.append(target_dict)
    loss_dict = model_det(images, new_targets)
    losses = sum(loss for loss in loss_dict.values())
    optimizer_det.zero_grad()
    losses.backward()
    optimizer_det.step()
    break

print("Object Detection training done.")


with open(ann_file) as f:
    coco_ann = json.load(f)
categories = {cat['id']: cat['name'] for cat in coco_ann['categories']}


model_det.eval()
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = T.ToTensor()(img).to(device)

    with torch.no_grad():
        predictions = model_det([img_tensor])

    boxes = predictions[0]['boxes'].cpu().numpy()
    labels = predictions[0]['labels'].cpu().numpy()

    for box, label in zip(boxes[:5], labels[:5]):  # show first 5 objects
        x1, y1, x2, y2 = box.astype(int)
        obj_name = categories.get(label, str(label))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, obj_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

    cv2.imshow("Camera Object Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
