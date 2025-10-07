def abcd():
    
    import numpy as np 
    import pandas as pd 
    import matplotlib.pyplot as plt 
    import seaborn as sns
    import os
    import torch
    from torchvision import transforms
    from torch.utils.data import Dataset, DataLoader , random_split
    from PIL import Image
    from torch import nn
    from tqdm import tqdm
    from torch.amp import autocast, GradScaler
    import random
    import pickle
    import string
    import glob



    print(torch.cuda.is_available())
    torch.cuda.get_device_name()


    train_path = r'C:\Sign Language\asl_dataset2\asl_alphabet train'
    print("Loading data from:", train_path)



    def extract_paths(path):
        img_path = []
        labels = []
        for label in os.listdir(path):
            if label.startswith('.'):
                continue
            if label == 'nothing' or label == 'space' or label == 'del':
                continue
            for img_file in os.listdir(os.path.join(path, label)):
                if img_file.endswith('.jpg'):
                    img_path.append(os.path.join(path, label, img_file))
                    labels.append(label)
            print(f"Processed {len(os.listdir(os.path.join(path, label)))} images for label: {label}")

        return img_path, labels



    img,label = extract_paths(train_path)
    print("Number of images:", len(img))
    print("Number of labels:", len(label))
    for i in range(5):
        print(f"Image Path: {img[i]}, Label: {label[i]}")



    test_path = r"C:\Sign Language\asl dataset2\asl alphabet test"
    print(test_path)
    def get_filepaths_and_labels(folder_path):
        filepaths = glob.glob(os.path.join(folder_path, "*.jpg"))
        labels = []

        for fp in filepaths:
            filename = os.path.basename(fp)  # e.g. "A test.jpg"
            if  "nothing test.jpg" in filename or "space test" in filename or "del test.jpg" in filename:
                continue
            label = filename.split(" ")[0]   # take part before " "
            labels.append(label.lower())

        return filepaths, labels    

    filepaths, test_labels = get_filepaths_and_labels(test_path)
    for i in range(5):
        print(f"Test Image Path: {filepaths[i]}, Label: {test_labels[i]}")

    type(filepaths)

    # for i in range(len(filepaths)):
    #     if "nothing test.jpg" in filepaths[i] or "space test" in filepaths[i] or "del test.jpg" in filepaths[i]:
    #         print(i)
    #         filepaths.pop(i)

    len(filepaths), len(test_labels)
    print(test_labels)
    sorted_labels = sorted(set(l.lower() for l in label))
    # sorted lowercase labels = sorted(set(label.lower()))
    print("Sorted labels:", sorted_labels)
    print("Type of Labels : ", type(sorted_labels))
    digits = [str(i) for i in range(10)]  # ['0','1',...,'9']

    # combine digits first, then letters
    final_labels = digits + sorted_labels

    print("Final Labels:", final_labels)
    print("Length:", len(final_labels))
    cls_to_idx = {cls : idx for idx,cls in enumerate(final_labels)}
    print("Class to index mapping:", cls_to_idx)
    idx_to_cls = {idx : cls for idx,cls in enumerate(final_labels)}
    print("Index to class mapping:", idx_to_cls)

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)), 
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(p=0.6),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.GaussianBlur(kernel_size=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5187, 0.4988, 0.5147],std=[0.2017, 0.2310, 0.2390])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5187, 0.4988, 0.5147],std=[0.2017, 0.2310, 0.2390])
    ])


    class ASLDataset(Dataset):
        def __init__(self,img_paths,labels,transforms=None):
            self.img_paths = img_paths
            self.labels = labels
            self.transforms = transforms

        def __len__(self):
            return len(self.img_paths)

        def __getitem__(self,idx):
            img_path = self.img_paths[idx]
            label = self.labels[idx]

            image = Image.open(img_path).convert("RGB")

            if self.transforms:
                image = self.transforms(image)

            return image, label


    encoded_labels = [cls_to_idx[l.lower()] for l in label]
    print("Length of Encoded labels:", len(encoded_labels))

    dataset = ASLDataset(img, encoded_labels, transforms=None)
    print(dataset)

    encoded_labels2 = [cls_to_idx[l.lower()] for l in test_labels]
    print("Length of Encoded labels:", len(encoded_labels2))

    test_dataset = ASLDataset(filepaths,encoded_labels2, transforms=test_transform)
    print(test_dataset)

    print(len(test_dataset),test_dataset[22][0].shape)

    print(len(dataset))

    print(idx_to_cls[test_dataset[22][1]])

    plt.imshow(test_dataset[22][0].permute(1, 2, 0))
    plt.title(idx_to_cls[test_dataset[22][1]])
    plt.axis('off')
    plt.tight_layout()

    train_ratio = int(0.85 * len(dataset))
    val_ratio   = len(dataset) - train_ratio 
    print(f"Train Ratio : {train_ratio}")
    print(f"Validation Ratio : {val_ratio}")

    print(len(dataset))

    # train ratio+val ratio
    # # Ensure reproducibility
    # generator = torch.Generator().manual seed(42)
    train_dataset,val_dataset = random_split(dataset,[train_ratio,val_ratio])#,generator=generator)
    print(f"Train Dataset Size: {len(train_dataset)}")
    print(f"Validation Dataset Size: {len(val_dataset)}")
    train_dataset.dataset.transforms = train_transform
    val_dataset.dataset.transforms = test_transform
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True,num_workers=6,pin_memory=True,prefetch_factor=2,persistent_workers=True)
    val_loader   = DataLoader(val_dataset,   batch_size=128, shuffle=False,num_workers=6,pin_memory=True,prefetch_factor=2,persistent_workers=True)  
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False,num_workers=6,pin_memory=True,prefetch_factor=2,persistent_workers=True)

    for x,y in train_loader: 
        print(x.shape, y)
        break

    num_labels  = len(final_labels)
    print(num_labels)


    class ASLModel(nn.Module):
        def __init__(self, num_classes):
            super(ASLModel, self).  init  ()
            self.convblock = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),

                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),   # 224 -> 112

                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),   # 112 -> 56

                nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),   # 56 -> 28

                nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),   # 28 -> 14

                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2)    # 14 -> 7
            )

            self.fcblock = nn.Sequential(
                nn.Flatten(),
                nn.Linear(512 * 7 * 7, 1024),  # final feature map is 512x7x7
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(1024, num_classes)
            )

        def forward(self, x):
            return self.fcblock(self.convblock(x))


    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)

    for batch in train_loader:
        print(type(batch), len(batch))
        print([type(x) for x in batch])
        break
    # checkpoint = torch.load(r"./CheckPoints/checkpoint epoch 50 val.pth")
    # print(checkpoint)
    model = ASLModel(num_classes=num_labels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
    # model.load state dict(checkpoint["model state dict"])
    # optimizer.load state dict(checkpoint["optimizer state dict"])
    # # if scheduler and checkpoint["scheduler state dict"]:
    # #     scheduler.load state dict(checkpoint["scheduler state"])
    # start epoch = checkpoint["epoch"] + 1
    print(f"Model : {model} \n\n\n Optimizer : {optimizer} \n\n\n Epoch : {0}")
    val_loss = []
    val_acc = []
    train_loss = []
    train_acc = []
    # with open(r"./Metrics/training history epoch 50.pkl", "rb") as f:
    #     history = pickle.load(f)

    # train loss = history["train loss"]
    # train acc  = history["train acc"]
    # val loss   = history["val loss"]
    # val acc    = history["val acc"]
    # num epochs = history["num epochs"]

    # print("Training history loaded ✅")
    type(val_loss),type(val_acc),type(train_loss),type(train_loss)
    # val loss = []
    # val acc = []
    def train(model, train_loader, val_loader, optimizer, criterion, epochs=10, device=None, accum_steps=2):

        for epoch in range(epochs):
            # ---- TRAIN ----
            model.train()
            running_loss = 0.0
            correct = 0
            seen = 0

            # tqdm progress bar for training
            loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}] [Training] ",leave = False)
            for images, labels in loop:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)


                outputs = model(images)
                loss = criterion(outputs, labels) 
                optimizer.zero_grad()
                loss.backward()


                optimizer.step()

                running_loss += loss.detach().item()
                _,predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                seen += labels.size(0)

                # update tqdm
                loop.set_postfix(loss=loss.item(), acc=correct / len(train_loader.dataset))

            train_epoch_loss = running_loss / seen
            train_epoch_acc = correct / seen

            # ---- VAL ----
            model.eval()
            val_loss_sum = 0.0
            val_correct = 0
            val_seen = 0

            with torch.no_grad():
                vloop = tqdm(val_loader,  desc=f"Epoch [{epoch+1}/{epochs}] [Validation] ",leave = False)
                for images, labels in vloop:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    outputs = model(images)
                    vloss = criterion(outputs, labels)
                    val_loss_sum += vloss.detach().item() 
                    _, predicted = torch.max(outputs, 1)
                    val_correct += (predicted == labels).sum().item()
                    val_seen += labels.size(0)

                    vloop.set_postfix(loss=loss.item(), acc=val_correct / len(val_loader.dataset))

            val_epoch_loss = val_loss_sum / max(val_seen, 1)
            val_epoch_acc = val_correct / max(val_seen, 1)

            scheduler.step(val_epoch_loss)

            # save results in lists
            # num epochs.append(epoch+1)
            train_loss.append(train_epoch_loss)
            train_acc.append(train_epoch_acc)
            val_loss.append(val_epoch_loss)
            val_acc.append(val_epoch_acc)
            current_lr = optimizer.param_groups[0]['lr']

            print(f"\nEpoch {epoch+1}/{epochs} | "
                  f"train loss {train_epoch_loss:.4f} train acc {train_epoch_acc:.4f} | "
                  f"val loss {val_epoch_loss:.4f} val acc {val_epoch_acc:.4f}"
                  f"Current LR: {current_lr:.6f}")


    train(model, train_loader, val_loader, optimizer, criterion, epochs=50,device = device, accum_steps=2)

    plt.figure(figsize=(12, 6))
    plt.plot(train_loss, label='Train Loss', marker='o')
    plt.plot(val_loss, label='Validation Loss', marker='o')
    plt.title('Loss Curves')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()
    plt.figure(figsize=(12, 6))
    plt.plot(train_acc, label='Train Accuracy', marker='o')
    plt.plot(val_acc, label='Validation Accuracy', marker='o')
    plt.title('Accuracy Curves')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid()

    torch.save({
        'epoch': 100,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        # 'scheduler state dict': scheduler.state dict(),
        'loss': val_loss,  # optional
    }, f'./checkpoint_epoch_100 val.pth')


    history = {
        "train loss": train_loss,
        "train acc": train_acc,
        "val loss": val_loss,
        "val acc": val_acc,
        "num epochs": 50,
    }

    with open("./Metrics/training history epoch 100.pkl", "wb") as f:
        pickle.dump(history, f)

    print("Training history saved")

    def show_predictions_random(dataset, model, rows=3, cols=3, class_names=None, device="cuda"):
        model.eval()
        total_images = rows * cols
        indices = random.sample(range(len(dataset)), total_images)  # pick random indices

        plt.figure(figsize=(cols * 3, rows * 3))

        for i, idx in enumerate(indices):
            img, label = dataset[idx]

            # add batch dimension
            img_tensor = img.unsqueeze(0).to(device)

            with torch.inference_mode():
                output = model(img_tensor)
                _, pred = torch.max(output, 1)

            img = img.permute(1, 2, 0).numpy()  # CHW -> HWC
            img = (img - img.min()) / (img.max() - img.min())  # scale [0,1]

            true_label = class_names[label] if class_names else str(label)
            pred_label = class_names[pred.item()] if class_names else str(pred.item())

            plt.subplot(rows, cols, i + 1)
            plt.imshow(img)
            plt.axis("off")
            color = "green" if pred.item() == label else "red"
            plt.title(f"P:{pred_label}\nT:{true_label}", color=color, fontsize=10)

        plt.tight_layout()
        plt.show()

    show_predictions_random(test_loader.dataset, model, rows=4, cols=4, class_names=idx_to_cls, device=device)


    def evaluate_model(model, loader, criterion, device="cuda"):
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.inference_mode():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)  # sum of batch loss
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_loss = running_loss / total
        avg_acc = correct / total

        return avg_loss, avg_acc
    val_loss, val_acc = evaluate_model(model, test_loader, criterion, device="cuda")
    print(f"Validation Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")

    # def predict_and_plot(model, img_path, transform, device, idx_to_cls, true_label=None):

    #     model.eval()
    #     # Load and preprocess image
    #     img = Image.open(img_path).convert("RGB")
    #     img_tensor = transform(img).unsqueeze(0).to(device)  # add batch dim

    #     with torch.no_grad():
    #         output = model(img_tensor)
    #         _, pred = torch.max(output, 1)

    #     # Prepare image for visualization
    #     img_vis = transform(img).permute(1, 2, 0).cpu().numpy()
    #     img_vis = (img_vis - img_vis.min()) / (img_vis.max() - img_vis.min())  # scale [0,1]

    #     # Predicted label
    #     pred_label = idx_to_cls[pred.item()] if idx_to_cls else str(pred.item())

    #     # Color coding
    #     if true_label is not None:
    #         color = "green" if pred_label == true_label else "red"
    #     else:
    #         color = "blue"

    #     # Plot
    #     plt.imshow(img_vis)
    #     plt.axis("off")
    #     title_text = f"P: {pred_label}"
    #     if true_label is not None:
    #         title_text += f" | T: {true_label}"
    #     plt.title(title_text, color=color, fontsize=10)
    #     plt.tight_layout()
    #     plt.show()

    # predict_and_plot(
    #     model=model,
    #     # img path=r"./asl dataset/p/hand1 p left seg 2 cropped.jpeg",
    #     img_path=r"./image.png",
    #     transform=train_transform,  # use same transform as validation
    #     device=device,
    #     idx_to_cls=idx_to_cls,
    #     true_label="a"
    # )


if __name__ == "__main__":
    abcd()