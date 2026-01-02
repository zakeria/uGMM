import sys
import os
cwd = os.getcwd()
parent_dir = os.path.abspath(os.path.join(cwd, '..'))
sys.path.append(parent_dir)

from ugmm_layer import *

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torchvision.datasets import MNIST
import torch.nn.functional as F

def testAccuracyFF(model, test_loader, batch_size, device):
    correct, total = 0, 0
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    model.eval()
    with torch.no_grad():
        for inputs, labels in test_loader:
            img = inputs.to(device)
            label = labels.to(device)

            outputs = model(img)
            _, predicted = torch.max(outputs, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            loss = criterion(outputs, label)
            running_loss += loss.item() * labels.size(0)

    accuracy = correct / total
    test_loss = running_loss / total
    print(f'Test Accuracy: {accuracy * 100:.2f}%')
    model.train()
    return accuracy, test_loss

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.flatten = nn.Flatten()
        
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(64)
        self.norm3 = nn.LayerNorm(10)

        self.fc1 = nn.Linear(28*28, 128)
        self.relu1 = nn.ReLU()
        
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        
        self.dropout = nn.Dropout(0.5)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.flatten(x)        
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        
        x = self.fc2(x)
        x = self.norm2(x)
        x = self.relu2(x)
        
        x = self.dropout(x)
        x = self.fc3(x)
        x = self.norm3(x)

        return x

class uGMMNN(nn.Module):
    def __init__(self):
        super(uGMMNN, self).__init__() 
        self.flatten = nn.Flatten()
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(64)
        self.norm3 = nn.LayerNorm(10)
        self.fc1 = uGMMLayer(n_nodes_in=28*28, n_nodes=128, dropout=0.5)
        self.fc2 = uGMMLayer(n_nodes_in=128, n_nodes=64, dropout=0.0)         
        self.fc3 = uGMMLayer(n_nodes_in=64, n_nodes=10, dropout=0.0)       

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.fc2(x)
        x = self.norm2(x)
        x = self.fc3(x)
        x = self.norm3(x) 
        return x

def mnistFF():
    torch.manual_seed(0)
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])    

    batch_size = 128

    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = "cuda"

    model = MLP()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=[20, 45, 60],
        gamma=0.1
    )
        
    criterion = nn.CrossEntropyLoss()

    num_epochs = 100
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch_index, (inputs, labels) in enumerate(train_loader):
            optimizer.zero_grad() 
            outputs = model(inputs.to(device))
            loss = criterion(outputs, labels.to(device))
            loss.backward() 
            optimizer.step()
            running_loss += loss.item() * inputs.size(0) 

        model.eval() 
        epoch_train_loss = running_loss / len(train_loader.dataset)
       
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item()}')
        test_acc, test_loss = testAccuracyFF(model, test_loader, batch_size, device)
        model.train() 
        scheduler.step()

def mnistuGMMNN():
        torch.manual_seed(0)
        transform = transforms.Compose([
        transforms.ToTensor(),
        ])  

        batch_size = 128

        train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        device = "cuda"
        model = uGMMNN().to(device)

        learning_rate = 1e-2
        decay_rate = 1e-6
        decay = []
        no_decay = []
        for name, param in model.named_parameters():    
            if name.endswith('.mu') or name.endswith('.w'):
                no_decay.append(param)
            elif name.endswith('.std'):
                decay.append(param)
            else:
                no_decay.append(param)

        optimizer = torch.optim.Adam(
            [
                {'params': decay, 'weight_decay': decay_rate},                
                {'params': no_decay, 'weight_decay': 0.0}
            ], 
            lr=learning_rate
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, 
            milestones=[40, 80], 
            # milestones=[40], 
            gamma=0.1
        )
        criterion = nn.CrossEntropyLoss()
        num_epochs = 100
        for epoch in range(num_epochs):
            model.train()  
            running_loss = 0.0
            for batch_index, (inputs, labels) in enumerate(train_loader):
                optimizer.zero_grad() 
                outputs = model(inputs.to(device))
                loss = criterion(outputs, labels.to(device))
                loss.backward() 
                optimizer.step()

            model.eval() 
            print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item()}')
            test_acc, test_loss = testAccuracyFF(model, test_loader, batch_size, device)
            model.train() 
            scheduler.step()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.dropout1 = nn.Dropout2d(0.25)

        with torch.no_grad():
            x = torch.zeros(1,1,28,28)
            x = self.pool(F.relu(self.conv2(F.relu(self.conv1(x)))))
            self.flatten_size = x.numel()

        self.fc1 = nn.Linear(self.flatten_size, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout1(x)
        x = torch.flatten(x,1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

class CNNuGMM(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)

        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(10)

        with torch.no_grad():
            x = torch.zeros(1,1,28,28)
            x = self.pool(F.relu(self.conv2(F.relu(self.conv1(x)))))
            self.flatten_size = x.numel()

        self.fc1 = uGMMLayer(self.flatten_size, 128, dropout=0.5)
        self.fc2 = uGMMLayer(128, 10, dropout=0.0)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x,1)
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.fc2(x)
        x = self.norm2(x)
        return x

def mnistCNN():
    torch.manual_seed(0)
    transform = transforms.Compose([ transforms.ToTensor(), ])    

    batch_size = 128

    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = "cuda"
    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=[20, 45],
        gamma=0.1
    )
    
    criterion = nn.CrossEntropyLoss()
    num_epochs = 100
    for epoch in range(num_epochs):
        model.train()  
        for batch_index, (inputs, labels) in enumerate(train_loader):
            optimizer.zero_grad() 
            outputs = model(inputs.to(device))
            loss = criterion(outputs, labels.to(device))
            loss.backward() 
            optimizer.step()  

        model.eval() 
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item()}')
        test_acc, test_loss = testAccuracyFF(model, test_loader, batch_size, device)
        model.train() 
        scheduler.step()

def mnistCNNuGMM():
    torch.manual_seed(0)
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])    

    batch_size = 128

    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = "cuda"
    model = CNNuGMM().to(device)    

    learning_rate = 1e-3
    decay_rate = 1e-6
    decay = []
    no_decay = []
    for name, param in model.named_parameters():    
        if name.endswith('.mu') or name.endswith('.w'): 
            no_decay.append(param)
        elif name.endswith('.std'):
            decay.append(param)
        else:
            no_decay.append(param)

    optimizer = torch.optim.Adam(
        [
            {'params': decay, 'weight_decay': decay_rate},                
            {'params': no_decay, 'weight_decay': 0.0}
        ], 
        lr=learning_rate
    )

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, 
        # milestones=[45, 80],
        milestones=[45],
        gamma=0.1
    )
    
    criterion = nn.CrossEntropyLoss()

    num_epochs = 100
    for epoch in range(num_epochs):
        model.train()  
        for batch_index, (inputs, labels) in enumerate(train_loader):
            optimizer.zero_grad() 
            outputs = model(inputs.to(device))
            loss = criterion(outputs, labels.to(device))
            loss.backward() 
            optimizer.step()  

        model.eval() 
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item()}')
        test_acc, test_loss = testAccuracyFF(model, test_loader, batch_size, device)
        model.train() 
        scheduler.step()

# mnistFF()
mnistuGMMNN()
# mnistCNN()
# mnistCNNuGMM()
