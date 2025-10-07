import cv2
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import mediapipe as mp
from torchvision import models
from albumentations.pytorch import ToTensorV2
import torchsummary
import albumentations as A
import warnings
warnings.filterwarnings('ignore')

# *******************************
# *       1. Load Model         *
# *******************************

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, pool=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=kernel//2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pool(x)
        return x

class SELite(nn.Module):
    """Small squeeze-excite block (channel attention)"""
    def __init__(self, ch, reduction=8):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, ch // reduction, 1)
        self.fc2 = nn.Conv2d(ch // reduction, ch, 1)
    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s

class CustomCNN(nn.Module):
    def __init__(self, num_classes=100, dropout=0.3):
        super().__init__()
        # Input assumed RGB 3x224x224
        self.stem = nn.Sequential(
            ConvBlock(3, 32, pool=True),   # 112
            ConvBlock(32, 48, pool=True),  # 56
        )
        self.body = nn.Sequential(
            ConvBlock(48, 64, pool=True),  # 28
            ConvBlock(64, 96, pool=True),  # 14
            ConvBlock(96, 160, pool=True), # 7
        )
        self.se = SELite(160, reduction=8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(160, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout*0.5),
            nn.Linear(256, num_classes)
        )
        self._init_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        x = self.se(x)
        x = self.head(x)
        return x

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


# **************************************************************
# *      Loading checkpoint from disk(THIS PC)                 *
# **************************************************************


model = CustomCNN(num_classes=39).to(device)
check = torch.load(r"C:\Sign Language\CheckPoints\best_custom_cnn.pth", map_location=device)
model.load_state_dict(check["model_state"])
# print(torchsummary.summary(model, (3, 224, 224)))
model.eval()

# *******************************
# *    2. Preprocessing         *
# *******************************

transform = A.Compose([A.Resize(height = 224, width = 224), A.Normalize(), ToTensorV2()])

idx_to_class = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'a', 11: 'b', 12: 'c', 13: 'd', 14: 'del', 15: 'e', 16: 'f', 17: 'g',
    18: 'h', 19: 'i', 20: 'j', 21: 'k', 22: 'l', 23: 'm', 24: 'n', 25: 'nothing',
    26: 'o', 27: 'p', 28: 'q', 29: 'r', 30: 's', 31: 'space', 32: 't',
    33: 'u', 34: 'v', 35: 'w', 36: 'x', 37: 'y', 38: 'z'
}

# **********************************
# *  3. Hand Detection (MediaPipe) *
# **********************************

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=4,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

# *******************************
# *     4. Webcam Inference     *
# *******************************

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Webcam not found 😒😒")
    exit()

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
           
            x_min, y_min = w, h
            x_max, y_max = 0, 0
            for lm in hand_landmarks.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                x_min, y_min = min(x_min, cx), min(y_min, cy)
                x_max, y_max = max(x_max, cx), max(y_max, cy)

            
            pad = 20
            x_min, y_min = max(0, x_min - pad), max(0, y_min - pad)
            x_max, y_max = min(w, x_max + pad), min(h, y_max + pad)

            
            hand_img = frame[y_min:y_max, x_min:x_max]
            if hand_img.size != 0:
                img_pil = Image.fromarray(cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB))
                augmented = transform(image=np.array(img_pil))   # ✅ pass as dict
                img = augmented["image"].unsqueeze(0).to(device)


                with torch.inference_mode():
                    out = model(img)
                    prob = torch.softmax(out, dim=1)
                    conf, pred = torch.max(prob, 1)
                    label = idx_to_class[pred.item()]
                    confidence = conf.item() * 100

                
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)
                cv2.putText(frame, f"{label} ({confidence:.1f}%)", 
                            (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 255, 0), 2)

            
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Sign Language Recognition (YOLO-style)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
