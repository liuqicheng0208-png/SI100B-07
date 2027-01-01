#!/usr/bin/env python
#-*- coding: utf-8 -*-
# Author: Zhenghao Li
# Date: 2024-11-08

import torch
import torch.nn as nn
from torchvision import models

import torch
import torch.nn as nn
import torch.nn.functional as F

class emotionNet(nn.Module):
    def __init__(self, printtoggle):
        super().__init__()
        self.print = printtoggle
      
        ### write your codes here ###
        #############################
        # step1:
        # Define the functions you need: convolution, pooling, activation, and fully connected functions.
        
        # Block 1: 输入 (B, 3, 48, 48) -> Conv -> (B, 64, 48, 48) -> Pool -> (B, 64, 24, 24)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        
        # Block 2: 输入 (B, 64, 24, 24) -> Conv -> (B, 128, 22, 22) -> Pool -> (B, 128, 11, 11)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=0)
        
        # Block 3: 输入 (B, 128, 11, 11) -> Conv -> (B, 256, 8, 8) -> Pool -> (B, 256, 4, 4)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=4, stride=1, padding=0)

        # 池化层和激活函数
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)

        # 全连接层 (Flatten 后的输入维度 = 256 * 4 * 4 = 4096)
        self.fc1 = nn.Linear(256 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 7)

    def forward(self, x):
        #Step 2
        # Using the functions your defined for forward propagate
        # First block: convolution -> maxpool -> relu
        x = self.leaky_relu(self.pool(self.conv1(x)))
        if self.print: print(f'First block: {list(x.shape)}')

        # Second block: convolution -> maxpool -> relu
        x = self.leaky_relu(self.pool(self.conv2(x)))
        if self.print: print(f'Second block: {list(x.shape)}')

        # Third block: convolution -> maxpool -> relu
        x = self.leaky_relu(self.pool(self.conv3(x)))
        if self.print: print(f'Third block: {list(x.shape)}')

        # Flatten for linear layers
        x = torch.flatten(x, start_dim=1)
        if self.print: print(f'Flatten: {list(x.shape)}')

        # fully connect layer
        x = self.leaky_relu(self.fc1(x))
        x = self.fc2(x)
        if self.print: print(f'Output: {list(x.shape)}')

        return x

def makeEmotionNet(printtoggle=False):
    model = emotionNet(False)

    #L_{CE} loss function
    lossfun = nn.CrossEntropyLoss()
    #optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr = .001, weight_decay=1e-5)

    return model, lossfun, optimizer