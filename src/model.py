"""Construccion de ViT-Base con timm."""
import timm
import torch.nn as nn


def build_model(num_classes=2, pretrained=True, model_name="vit_base_patch16_224"):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model


def freeze_backbone(model):
    for name, param in model.named_parameters():
        if "head" not in name:
            param.requires_grad = False


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
