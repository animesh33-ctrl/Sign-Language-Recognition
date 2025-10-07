import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
import mediapipe as mp
from torchvision import models
import warnings
warnings.filterwarnings('ignore')

# *******************************
# *       1. Load Model         *
# *******************************

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SignNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, freeze_backbone=False):
        super().__init__()
        
        
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        
        
        self.feature_extractor = backbone.features
          
        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
        

        self.custom_conv = nn.Sequential(
            nn.Conv2d(1280, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),   
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  
        )
        
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.feature_extractor(x)   
        x = self.custom_conv(x)         
        x = torch.flatten(x, 1)         
        x = self.classifier(x)          
        return x

# **************************************************************
# *      Loading checkpoint from disk(THIS PC)                 *
# **************************************************************


model = SignNet(num_classes=39).to(device)
check = torch.load(r"C:\Sign Language\CheckPoints\checkpoint_new_pr_30.pth", map_location=device)
model.load_state_dict(check["model_state"])
model.eval()

# *******************************
# *    2. Preprocessing         *
# *******************************

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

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
                img = transform(img_pil).unsqueeze(0).to(device)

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
