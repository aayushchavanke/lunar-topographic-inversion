"""Four compact models for lunar crater-versus-mound classification."""
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


def _resnet_encoder(pretrained: bool, in_channels: int = 3):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    net = resnet18(weights=weights)
    if in_channels != 3:
        old = net.conv1
        conv = nn.Conv2d(in_channels, old.out_channels, kernel_size=old.kernel_size,
                         stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            if in_channels == 1:
                conv.weight.copy_(old.weight.mean(dim=1, keepdim=True))
            else:
                nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        net.conv1 = conv
    features = net.fc.in_features
    net.fc = nn.Identity()
    return net, features


class OpticalResNet18(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.encoder, n = _resnet_encoder(pretrained, 3)
        self.head = nn.Linear(n, num_classes)

    def forward(self, image, dem=None, solar=None):
        return self.head(self.encoder(image))


class DEMResNet18(nn.Module):
    """DEM channels: elevation, x-gradient, y-gradient."""
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.encoder, n = _resnet_encoder(pretrained, 3)
        self.head = nn.Linear(n, num_classes)

    def forward(self, image=None, dem=None, solar=None):
        if dem is None:
            raise ValueError("DEMResNet18 requires dem input.")
        return self.head(self.encoder(dem))


class DualEncoderFusion(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.optical_encoder, n1 = _resnet_encoder(pretrained, 3)
        self.dem_encoder, n2 = _resnet_encoder(pretrained, 3)
        self.head = nn.Sequential(nn.Linear(n1 + n2, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(0.25), nn.Linear(256, num_classes))

    def forward(self, image, dem=None, solar=None):
        if dem is None:
            raise ValueError("DualEncoderFusion requires dem input.")
        features = torch.cat([self.optical_encoder(image), self.dem_encoder(dem)], dim=1)
        return self.head(features)


class SolarAwareFusion(nn.Module):
    """Optical + DEM + [incidence, sin(azimuth), cos(azimuth), emission]."""
    def __init__(self, num_classes=2, pretrained=True, solar_features=4):
        super().__init__()
        self.optical_encoder, n1 = _resnet_encoder(pretrained, 3)
        self.dem_encoder, n2 = _resnet_encoder(pretrained, 3)
        self.solar_encoder = nn.Sequential(nn.Linear(solar_features, 32), nn.ReLU(inplace=True),
                                           nn.Linear(32, 32), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(n1 + n2 + 32, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, image, dem=None, solar=None):
        if dem is None or solar is None:
            raise ValueError("SolarAwareFusion requires dem and solar inputs.")
        features = torch.cat([self.optical_encoder(image), self.dem_encoder(dem),
                              self.solar_encoder(solar)], dim=1)
        return self.head(features)


def build_model(name: str, pretrained: bool = True, num_classes: int = 2):
    models = {
        "optical": OpticalResNet18,
        "dem": DEMResNet18,
        "fusion": DualEncoderFusion,
        "solar_fusion": SolarAwareFusion,
    }
    if name not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(models)}")
    return models[name](num_classes=num_classes, pretrained=pretrained)
