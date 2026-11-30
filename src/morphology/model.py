import torch
from torch import nn

class MorphologyFusion(nn.Module):
    """ResNet50 2048 + MLP 64 -> 8. RGB branch retains its original initial head weights."""
    def __init__(self, backbone, num_classes=8):
        super().__init__()
        old=backbone.fc
        if old.in_features!=2048: raise ValueError('Expected ResNet50 2048-D head')
        self.backbone=backbone; self.backbone.fc=nn.Identity()
        self.morphology=nn.Sequential(nn.Linear(30,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.LayerNorm(64))
        self.classifier=nn.Linear(2112,num_classes)
        with torch.no_grad():
            self.classifier.weight[:,:2048].copy_(old.weight)
            self.classifier.bias.copy_(old.bias)
    def forward_features(self, inputs):
        images,morph=inputs
        z=self.backbone(images).flatten(1)
        return torch.cat((z,self.morphology(morph)),dim=1)
    def forward_head(self, z, pre_logits=False):
        return z if pre_logits else self.classifier(z)
    def forward(self, inputs):
        return self.forward_head(self.forward_features(inputs))
