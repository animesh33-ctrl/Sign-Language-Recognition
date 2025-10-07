import cv2
import os 
import torch
from model import model
from PIL import Image
from torchvision import transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(torch.cuda.get_device_name()+"\n")

check = torch.load(r"C:\Sign Language\CheckPoints\checkpoint_new_pr_25.pth",map_location = device)
model.load_state_dict(check['model_state'])

val_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5]),
])

idx_to_cls = {0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9', 10: 'a', 11: 'b', 12: 'c', 13: 'd', 14: 'del', 15: 'e',
     16: 'f', 17: 'g', 18: 'h', 19: 'i', 20: 'j', 21: 'k', 22: 'l', 23: 'm', 24: 'n', 25: 'nothing', 26: 'o', 27: 'p', 28: 'q', 29: 'r', 30: 's',
     31: 'space', 32: 't', 33: 'u', 34: 'v', 35: 'w', 36: 'x', 37: 'y', 38: 'z'}

def predict_images_with_boxes(model, transform, image_folder, idx_to_class, device="cuda", avail_label=False):
    model.eval()
    model.to(device)

    valid_exts = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]

    # Before your loop
    cv2.namedWindow("Prediction", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Prediction", 800, 800)  # Resize to a larger window


    for file in os.listdir(image_folder):
        if os.path.splitext(file)[1].lower() not in valid_exts:
            continue

        img_path = os.path.join(image_folder, file)
        pil_img = Image.open(img_path).convert("RGB")  
        img_cv = cv2.imread(img_path)  

        # Extract true label from filename if avail_label is True
        true_label = None
        if avail_label:
            true_label = file.split('_')[0]  # first word before '_' or space

        # Preprocess for model
        img_tensor = transform(pil_img).unsqueeze(0).to(device)

        # Prediction
        with torch.inference_mode():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
            pred_label = idx_to_class[pred.item()]
            confidence = conf.item() * 100

        # Draw YOLO-style bounding box (whole image)
        h, w, _ = img_cv.shape
        cv2.rectangle(img_cv, (0, 0), (w, h), (0, 255, 0), 2)

        # Build text string
        if avail_label and true_label is not None:
            text = f"True: {true_label.lower()} | Pred: {pred_label} ({confidence:.1f}%)"
            print(f"True: {true_label.lower()} | Pred: {pred_label} ({confidence:.1f}%)\n")
        else:
            text = f"Pred: {pred_label} ({confidence:.1f}%)"
            print(f"Pred: {pred_label} ({confidence:.1f}%)\n")

        # Put text on image
        cv2.putText(img_cv, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        # Show image
        cv2.imshow("Prediction", img_cv)
        key = cv2.waitKey(0)
        if key == ord("q"):  
            print("\nDirect Exited!!!")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    predict_images_with_boxes(model=model,transform=val_tf,image_folder="./asl_dataset2/asl_alphabet_test",idx_to_class=idx_to_cls,device=device,avail_label=True)