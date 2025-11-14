"""flower-tutorial: A Flower / PyTorch app."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

import os
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import torchvision.models as models

class Net(nn.Module):
    """Model (simple CNN adapted from 'PyTorch: A 60 Minute Blitz')"""

    def __init__(self):
        super(Net, self).__init__()

        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        for param in self.resnet.parameters():
            param.requires_grad = False
        self.num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity() 

        self.cnn = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            # nn.Conv2d(3, 64, kernel_size=5, padding=2, stride=1),
            # nn.ReLU(inplace=True),
            # nn.MaxPool2d(2, 2),

            # nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1),
            # nn.ReLU(inplace=True),
            # nn.MaxPool2d(2, 2),

            # nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=1),
            # nn.ReLU(inplace=True),

            # nn.Flatten(),
            # nn.Linear(65536, 512),
            # nn.ReLU(inplace=True),
        )

        self.fc = nn.Sequential(
            nn.Linear(512, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def euclidean_distance(self, x, y):
        return torch.sqrt(torch.sum(torch.pow(x - y, 2), dim=1, keepdim=True))

    def forward_once(self, x):
        output = self.resnet(x)
        output = self.cnn(output)
        return output

    def forward(self, input1, input2):
        output1 = self.forward_once(input1)
        output2 = self.forward_once(input2)
        # combined = torch.cat((output1, output2), dim=1)
        # output = self.fc(combined)
        # output = output.squeeze()
        output = self.euclidean_distance(output1, output2)

        return output

pytorch_transforms = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
    return batch

class PairDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None):
        self.pairs = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform or transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs.iloc[idx]
        img1_path = os.path.join(self.img_dir, row['image_1'])
        img2_path = os.path.join(self.img_dir, row['image_2'])
        label = row['label']

        img1 = Image.open(img1_path).convert("RGB")
        img2 = Image.open(img2_path).convert("RGB")

        img1 = self.transform(img1)
        img2 = self.transform(img2)

        return img1, img2, torch.tensor(label, dtype=torch.float32)

def load_local_data(cid):
    train_txt_path = f"D:/Pessoal/faculdade - unicamp/mo809/final_project/DATASET_final_project/client_{cid}/test.txt"
    test_txt_path = f"D:/Pessoal/faculdade - unicamp/mo809/final_project/DATASET_final_project/client_{cid}/test.txt"
    img_dir = f"D:/Pessoal/faculdade - unicamp/mo809/final_project/DATASET_final_project/client_{cid}"

    train_dataset = PairDataset(train_txt_path, img_dir)
    test_dataset = PairDataset(test_txt_path, img_dir)

    trainloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=8, shuffle=True)

    return trainloader, testloader

def load_data(partition_id: int, num_partitions: int):
    # Only initialize `FederatedDataset` once

    trainloader, testloader = load_local_data(partition_id)

    return trainloader, testloader


def contrastive_loss(y_pred, y_true, margin=1.0):
    y_true = y_true.float()

    square_pred = torch.pow(y_pred, 2)
    margin_square = torch.pow(torch.clamp(margin - y_pred, min=0.0), 2)
    loss = torch.mean(y_true * square_pred + ((1 - y_true)* margin_square))
    return loss

def threashold_contrastive_loss(dist, m):
    """dist < m --> 1 else 0"""

    threashold = dist.clone()
    threashold.data.fill_(m)
    return (dist < threashold).float().view(-1, 1)

def test_against_data(margin, label, dataset, net):
    # Training accuracy
    net.eval()  # Change model to 'eval' mode (BN uses moving mean/var).
    correct = 0.0
    total = 0.0
    loss = 0.0
    criterion = contrastive_loss
    for batch in dataset:
        images_1 = batch[0]
        images_2 = batch[1]
        labels = batch[2]
        labels = labels.view(-1, 1).float()

        outputs = net(images_1, images_2)
        loss += criterion(outputs, labels)
        output_labels = threashold_contrastive_loss(outputs, margin)

        total += labels.size(0)
        correct += (output_labels == labels).sum().item()

    accuracy = correct / total
    loss = loss / len(dataset)
    # print(f'Accuracy of the model on the {total} {label} images: {(100 * correct / total)}')
    return loss, accuracy

def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = contrastive_loss

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    running_loss = 0.0
    all_epoch_losses = []

    for epoch in range(epochs):
        running_loss = 0.0
        for batch in trainloader:
            images_1 = batch[0].to(device)
            images_2 = batch[1].to(device)
            labels = batch[2].to(device)
            optimizer.zero_grad()

            outputs = net(images_1, images_2)
            outputs = outputs.view(-1)
            labels = labels.view(-1).float()

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
        
        avg_loss_epoch = running_loss / len(trainloader)
        all_epoch_losses.append(avg_loss_epoch)
        


        # print(f'Epoch {epoch}, Loss: {loss}')
    avg_trainloss = sum(all_epoch_losses) / len(all_epoch_losses)

    # accuracy = test_against_data(0.5, 'training', trainloader, net)

    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    net.eval()
    criterion = contrastive_loss

    loss = 0.0
    with torch.no_grad():
        for batch in testloader:
            images_1 = batch[0].to(device)
            images_2 = batch[1].to(device)
            labels = batch[2].to(device)
            outputs = net(images_1, images_2)

            loss += criterion(outputs, labels).item()
    
    _, accuracy = test_against_data(0.5, 'testing', testloader, net)
    # accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy
