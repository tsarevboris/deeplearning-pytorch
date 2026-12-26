
import numpy as np
import datetime

import torch
from torch.utils.tensorboard import SummaryWriter

import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

class StepByStep(object):
    def __init__(self, model, loss_fn, optimizer):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)

        self.train_loader = None
        self.val_loader = None
        self.writer = None

        self.losses = []
        self.val_losses = []
        self.total_epochs = 0

        self.train_step = self._make_train_step()
        self.val_step = self._make_val_step()

    def to(self, device):
        self.device = device
        self.model.to(self.device)

    def set_loaders(self, train_loader, val_loader):
        self.train_loader = train_loader
        self.val_loader = val_loader

    def set_tensorboard(self, name, folder='runs'):
        suffix = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.writer = SummaryWriter(f"{folder}/{name}_{suffix}")

    def set_seed(self, seed=42):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed)
        np.random.seed(seed)

    def train(self, epochs, seed=42):
        self.set_seed(seed)

        for epoch in range(epochs):
            train_loss = self._mini_batch(validation=False)
            val_loss = self._mini_batch(validation=True)

            self.losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.total_epochs += 1

            if self.writer:
                scalars = {'training': train_loss}
                if val_loss is not None:
                    scalars['validation'] = val_loss
                self.writer.add_scalars('Loss', scalars, epoch)

        if self.writer:
            self.writer.flush()

    def predict(self, x):
        self.model.eval()

        x_tensor = torch.as_tensor(x).float()
        x_pred_tensor = self.model(x_tensor.to(self.device))

        self.model.train()

        return x_pred_tensor.detach().cpu().numpy()

    def plot_losses(self):
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, self.total_epochs + 1), self.losses, label='Training Loss')
        if self.val_losses:
            plt.plot(range(1, self.total_epochs + 1), self.val_losses, label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.yscale('log')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.tight_layout()
        plt.show()

    def add_graph(self):
        if self.train_loader and self.writer:
            x, y = next(iter(self.train_loader))
            x, y = x.to(self.device), y.to(self.device)
            self.writer.add_graph(self.model, x)

    def save_checkpoint(self, path):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'losses': self.losses,
            'val_losses': self.val_losses,
            'epoch': self.total_epochs
        }, path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.losses = checkpoint['losses']
        self.val_losses = checkpoint['val_losses']
        self.total_epochs = checkpoint['epoch']

        self.model.train()

    def _make_train_step(self):
        def perform_train_step(x, y):
            self.model.train()
            y_pred = self.model(x)

            loss = self.loss_fn(y_pred, y)
            loss.backward()

            self.optimizer.step()
            self.optimizer.zero_grad()

            return loss.item()

        return perform_train_step

    def _make_val_step(self):
        def perform_val_step(x, y):
            self.model.eval()

            with torch.no_grad():
                y_pred = self.model(x)
                loss = self.loss_fn(y_pred, y)

            return loss.item()

        return perform_val_step

    def _mini_batch(self, validation=False):
        loader = self.val_loader if validation else self.train_loader
        step = self.val_step if validation else self.train_step

        if loader is None:
            return None

        total_loss = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            total_loss += step(x, y)

        return total_loss / len(loader)
    