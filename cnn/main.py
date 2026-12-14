
# code to train CNN and SqueezeNet adapted for CIFAR-100
import os
import time
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torchvision
from torchvision import datasets, transforms
from torchvision.transforms import v2

start_time = 0.0
last_train_loss = 0.0
last_train_time = 0.0
NUM_CLASSES = 100
SQUEEZENET_WEIGHTS_PATH = "squeezenet1_1-b8a52dc0.pth"

transform = v2.Compose([
    v2.RandomCrop(32, padding=4),
    v2.RandomHorizontalFlip(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_per_class_accuracy(classes, true_labels, pred_labels) -> None:
    correct_pred = {classname: 0 for classname in classes}
    total_pred = {classname: 0 for classname in classes}
    for label, prediction in zip(true_labels, pred_labels):
        classname = classes[int(label)]
        total_pred[classname] += 1
        if int(label) == int(prediction):
            correct_pred[classname] += 1

    for classname in classes:
        total = total_pred[classname]
        acc = (100.0 * correct_pred[classname] / total) if total > 0 else 0.0
        print(f"Accuracy for class: {classname:15s} is {acc:.1f} % ({correct_pred[classname]}/{total})")


class Net(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)

        self.conv5 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)

        x = F.relu(self.bn5(self.conv5(x)))
        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


def get_dataloaders(batch_size: int = 64, num_workers: int = 2):
    pin_memory = torch.cuda.is_available()
    trainset = torchvision.datasets.CIFAR100(
        root='./data', train=True, download=True, transform=transform
    )
    testset = torchvision.datasets.CIFAR100(
        root='./data', train=False, download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    classes = tuple(trainset.classes)
    return trainloader, testloader, classes


def evaluate_cnn_loss(net, testloader, criterion, device):
    net.eval()
    test_loss_sum = 0.0
    total_batches = 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs = inputs.to(device, non_blocking=torch.cuda.is_available())
            labels = labels.to(device, non_blocking=torch.cuda.is_available())
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            test_loss_sum += loss.item()
            total_batches += 1
    return test_loss_sum / max(1, total_batches)


def train_model(trainloader, classes, epochs: int = 20, testloader=None):
    global start_time, last_train_loss, last_train_time
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = Net(num_classes=len(classes)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    total_train_loss = 0.0
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for epoch in range(epochs):
        net.train()
        epoch_loss_sum = 0.0
        epoch_batches = 0
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            inputs = inputs.to(device, non_blocking=torch.cuda.is_available())
            labels = labels.to(device, non_blocking=torch.cuda.is_available())

            optimizer.zero_grad(set_to_none=True)

            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            batch_loss = loss.item()
            total_train_loss += batch_loss
            epoch_loss_sum += batch_loss
            epoch_batches += 1
            running_loss += batch_loss
            if i % 200 == 199:
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 200:.3f}')
                running_loss = 0.0

        scheduler.step()
        avg_train_loss = epoch_loss_sum / max(1, epoch_batches)
        if testloader is not None:
            avg_test_loss = evaluate_cnn_loss(net, testloader, criterion, device)
            print(f"Epoch [{epoch + 1}/{epochs}] - Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")
        else:
            print(f"Epoch [{epoch + 1}/{epochs}] - Train Loss: {avg_train_loss:.4f}")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    last_train_time = time.perf_counter() - start_time
    last_train_loss = total_train_loss

    print('Finished Training')

    PATH = './cifar100_net.pt'
    torch.save(net.state_dict(), PATH)
    return total_train_loss, last_train_time


def test_model(testloader, classes, total_train_loss: float = None, train_time: float = None):
    PATH = './cifar100_net.pt'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    dataiter = iter(testloader)
    images, labels = next(dataiter)
    print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:15s}' for j in range(4)))

    net = Net(num_classes=len(classes)).to(device)
    net.load_state_dict(torch.load(PATH, weights_only=True, map_location=device))
    net.eval()

    with torch.no_grad():
        outputs = net(images.to(device, non_blocking=torch.cuda.is_available()))
    _, predicted = torch.max(outputs, 1)
    print('Predicted:   ', ' '.join(f'{classes[predicted[j]]:15s}' for j in range(4)))

    correct = 0
    total = 0
    true_labels = []
    pred_labels = []

    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images = images.to(device, non_blocking=torch.cuda.is_available())
            labels = labels.to(device, non_blocking=torch.cuda.is_available())
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            true_labels.extend(labels.cpu().tolist())
            pred_labels.extend(predicted.cpu().tolist())

    print(f'Accuracy of the network on the {total} test images: {100 * correct // total} %')
    print_per_class_accuracy(classes, true_labels, pred_labels)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    final_train_loss = last_train_loss if total_train_loss is None else total_train_loss
    final_train_time = last_train_time if train_time is None else train_time
    param_count = count_trainable_params(net)

    print({
        "model": "CustomCNN",
        "parameter_count": param_count,
        "parameter_count_M": round(param_count / 1e6, 4),
        "total_train_loss": round(final_train_loss, 6),
        "training_time_sec": round(final_train_time, 2),
    })


def squeezeNetv1():
    lr = 1e-3
    is_load = False
    is_save = False
    is_draw_conf = True
    num_epochs = 20
    use_cuda = torch.cuda.is_available()
    device = 'cuda' if use_cuda else 'cpu'
    best_acc = 0.0
    print(f"SqueezeNet using device: {device}")

    class Fire(nn.Module):
        def __init__(self, inplanes: int, squeeze_planes: int, expand1x1_planes: int, expand3x3_planes: int) -> None:
            super().__init__()
            self.inplanes = inplanes
            self.squeeze = nn.Conv2d(inplanes, squeeze_planes, kernel_size=1)
            self.squeeze_activation = nn.ReLU(inplace=True)
            self.expand1x1 = nn.Conv2d(squeeze_planes, expand1x1_planes, kernel_size=1)
            self.expand1x1_activation = nn.ReLU(inplace=True)
            self.expand3x3 = nn.Conv2d(squeeze_planes, expand3x3_planes, kernel_size=3, padding=1)
            self.expand3x3_activation = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.squeeze_activation(self.squeeze(x))
            return torch.cat(
                [self.expand1x1_activation(self.expand1x1(x)), self.expand3x3_activation(self.expand3x3(x))], 1
            )

    class SqueezeNet(nn.Module):
        def __init__(self, version: str = "1_0", num_classes: int = 1000, dropout: float = 0.5) -> None:
            super().__init__()

            self.num_classes = num_classes
            if version == "1_0":
                self.features = nn.Sequential(
                    nn.Conv2d(3, 96, kernel_size=7, stride=2),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                    Fire(96, 16, 64, 64),
                    Fire(128, 16, 64, 64),
                    Fire(128, 32, 128, 128),
                    nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                    Fire(256, 32, 128, 128),
                    Fire(256, 48, 192, 192),
                    Fire(384, 48, 192, 192),
                    Fire(384, 64, 256, 256),
                    nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                    Fire(512, 64, 256, 256),
                )
            elif version == "1_1":
                self.features = nn.Sequential(
                    nn.Conv2d(3, 64, kernel_size=3, stride=2),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                    Fire(64, 16, 64, 64),
                    Fire(128, 16, 64, 64),
                    nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                    Fire(128, 32, 128, 128),
                    Fire(256, 32, 128, 128),
                    nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                    Fire(256, 48, 192, 192),
                    Fire(384, 48, 192, 192),
                    Fire(384, 64, 256, 256),
                    nn.Identity(),
                    Fire(512, 64, 256, 256),
                )
            else:
                raise ValueError(f"Unsupported SqueezeNet version {version}: 1_0 or 1_1 expected")

            final_conv = nn.Conv2d(512, self.num_classes, kernel_size=1)
            self.classifier = nn.Sequential(
                nn.Dropout(p=dropout), final_conv, nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1))
            )

            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    if m is final_conv:
                        init.normal_(m.weight, mean=0.0, std=0.01)
                    else:
                        init.kaiming_uniform_(m.weight)
                    if m.bias is not None:
                        init.constant_(m.bias, 0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.features(x)
            x = self.classifier(x)
            return torch.flatten(x, 1)

    def load_squeezenet_weights(model: nn.Module, checkpoint: dict) -> None:
        state_dict = checkpoint.get("state_dict", checkpoint)
        remapped = {}
        for k, v in state_dict.items():
            clean_k = k.removeprefix("module.")
            if clean_k.startswith("features.12."):
                clean_k = "features.13." + clean_k.removeprefix("features.12.")
            remapped[clean_k] = v
        model.load_state_dict(remapped, strict=False)

    class Train(nn.Module):
        def __init__(self):
            super().__init__()
            print('==> Preparing data..')
            self.transform_train = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.RandomCrop(160, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])

            self.transform_test = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])

            trainset = datasets.CIFAR100(
                root='./data', train=True, download=True, transform=self.transform_train
            )
            testset = datasets.CIFAR100(
                root='./data', train=False, download=True, transform=self.transform_test
            )

            self.trainloader = torch.utils.data.DataLoader(
                trainset, batch_size=64, shuffle=True, num_workers=2, pin_memory=use_cuda
            )
            self.testloader = torch.utils.data.DataLoader(
                testset, batch_size=64, shuffle=False, num_workers=2, pin_memory=use_cuda
            )

            self.classes = tuple(trainset.classes)
            self.ls_train_acc = []
            self.ls_test_acc = []
            self.total_train_loss = 0.0

            print('==> Building model..')
            self.model = SqueezeNet(version="1_1", num_classes=1000)

            if not os.path.isfile(SQUEEZENET_WEIGHTS_PATH):
                try:
                    from torchvision.models import squeezenet1_1, SqueezeNet1_1_Weights
                    print("Downloading official SqueezeNet 1.1 weights...")
                    tv_model = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1)
                    torch.save(tv_model.state_dict(), SQUEEZENET_WEIGHTS_PATH)
                except Exception as exc:
                    print(f"Could not download weights automatically ({exc}); using fresh weights.")

            if os.path.isfile(SQUEEZENET_WEIGHTS_PATH):
                print("Loading checkpoint from ImageNet...")
                checkpoint = torch.load(SQUEEZENET_WEIGHTS_PATH, weights_only=True, map_location=device)
                load_squeezenet_weights(self.model, checkpoint)

            # Finetune classifier for CIFAR-100 (100 classes)
            self.model.classifier[1] = nn.Conv2d(512, NUM_CLASSES, kernel_size=(1, 1), stride=(1, 1))
            self.model.classifier[2] = nn.Identity()
            self.model.num_classes = NUM_CLASSES
            self.model = self.model.to(device)

            if is_load:
                print('==> Resuming from checkpoint..')
                assert os.path.isdir('checkpoint'), 'Error: no checkpoint directory found!'
                checkpoint = torch.load('./checkpoint/ckpt.pth', weights_only=True, map_location=device)
                self.model.load_state_dict(checkpoint)

            self.criterion = nn.CrossEntropyLoss()
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr,
                betas=(0.9, 0.999),
                eps=1e-08,
                weight_decay=5e-4,
            )
            self.scaler = torch.amp.GradScaler('cuda', enabled=use_cuda)
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.90)

        def train(self):
            last_epoch = 0
            total_batches = len(self.trainloader)
            self.total_train_loss = 0.0
            final_true_label, final_pred_label = None, None
            for epoch in range(num_epochs):
                self.model.train()
                last_epoch = epoch + 1
                print('\nEpoch | %d' % last_epoch)
                train_loss = 0.0
                correct = 0
                total = 0
                for batch_idx, (inputs, targets) in enumerate(self.trainloader, 1):
                    inputs = inputs.to(device, non_blocking=use_cuda)
                    targets = targets.to(device, non_blocking=use_cuda)
                    self.optimizer.zero_grad(set_to_none=True)

                    with torch.amp.autocast('cuda', enabled=use_cuda):
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, targets)

                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    batch_loss = loss.item()
                    self.total_train_loss += batch_loss
                    train_loss += batch_loss
                    _, predicted = outputs.max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()

                    if batch_idx == 1 or batch_idx % 200 == 0 or batch_idx == total_batches:
                        print(f'  Batch {batch_idx}/{total_batches} | loss: {loss.item():.3f}')

                avg_train_loss = train_loss / max(1, total_batches)
                train_acc = 100.0 * (correct / total)
                print('Train Loss: %.4f | Avg Train Loss: %.4f | Acc: %.3f%%' % (train_loss, avg_train_loss, train_acc))
                if last_epoch % 5 == 0:
                    self.ls_train_acc.append(train_acc)

                self.scheduler.step()
                final_true_label, final_pred_label = self.test(last_epoch, avg_train_loss=avg_train_loss)

            return final_true_label, final_pred_label

        def test(self, epoch, avg_train_loss=None):
            nonlocal best_acc
            self.model.eval()
            test_loss = 0.0
            correct = 0
            total = 0

            true_label = []
            pred_label = []
            with torch.no_grad():
                for inputs, targets in self.testloader:
                    inputs = inputs.to(device, non_blocking=use_cuda)
                    targets = targets.to(device, non_blocking=use_cuda)
                    with torch.amp.autocast('cuda', enabled=use_cuda):
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, targets)

                    test_loss += loss.item()
                    _, predicted = outputs.max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()

                    true_label += targets.cpu().tolist()
                    pred_label += predicted.cpu().tolist()

            avg_test_loss = test_loss / max(1, len(self.testloader))
            test_acc = 100.0 * (correct / total)
            if avg_train_loss is not None:
                print(f'Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f} | Test Acc: {test_acc:.3f}%')
            else:
                print('Test Loss: %.4f | Avg Test Loss: %.4f | Acc: %.3f%%' % (test_loss, avg_test_loss, test_acc))

            if epoch % 5 == 0:
                self.ls_test_acc.append(test_acc)

            if is_save and test_acc > best_acc:
                print('Saving..')
                os.makedirs('checkpoint', exist_ok=True)
                torch.save(self.model.state_dict(), './checkpoint/ckpt.pth')
                best_acc = test_acc

            return true_label, pred_label

        def draw_confusion_matrix(self, true_labels, pred_labels):
            c_matrix = confusion_matrix(y_true=true_labels, y_pred=pred_labels, labels=list(range(len(self.classes))))
            plt.figure(figsize=(20, 18))
            sns.heatmap(
                c_matrix,
                annot=False,
                xticklabels=self.classes,
                yticklabels=self.classes,
                cmap="Blues",
            )
            plt.xlabel('Predicted Label', fontsize=10, labelpad=11)
            plt.ylabel('True Label', fontsize=10)
            plt.title('CIFAR-100 Confusion Matrix (Counts)')
            plt.tight_layout()
            plt.show()

    t = Train()
    if use_cuda:
        torch.cuda.synchronize()
    train_start = time.perf_counter()

    true_labels, pred_labels = t.train()

    if use_cuda:
        torch.cuda.synchronize()
    training_time = time.perf_counter() - train_start

    print_per_class_accuracy(t.classes, true_labels, pred_labels)

    param_count = count_trainable_params(t.model)
    print({
        "model": "SqueezeNet1_1",
        "parameter_count": param_count,
        "parameter_count_M": round(param_count / 1e6, 4),
        "total_train_loss": round(t.total_train_loss, 6),
        "training_time_sec": round(training_time, 2),
    })

    if is_draw_conf and true_labels is not None:
        t.draw_confusion_matrix(true_labels, pred_labels)


def main():
    if torch.cuda.is_available():
        cudnn.benchmark = True

    trainloader, testloader, classes = get_dataloaders(batch_size=64, num_workers=2)

    if False:
        t_loss, t_time = train_model(trainloader, classes, epochs=20, testloader=testloader)
        test_model(testloader, classes, total_train_loss=t_loss, train_time=t_time)
    if True:
        squeezeNetv1()


if __name__ == '__main__':
    main()
