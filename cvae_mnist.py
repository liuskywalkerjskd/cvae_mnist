import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np


class ImprovedCVAE(nn.Module):
    """改进的条件变分自编码器 (Conditional Variational Autoencoder, CVAE)"""

    def __init__(self, image_size=784, hidden_dims=[512, 256], latent_dim=32,
                 num_classes=10, use_batch_norm=True):
        """
        初始化模型参数
        :param image_size: 输入图像展开后的维度 (MNIST 为 28x28=784)
        :param hidden_dims: 编码器和解码器的隐藏层维度
        :param latent_dim: 潜在空间维度 (z 的大小)
        :param num_classes: 条件类别数 (MNIST 为 10 类数字)
        :param use_batch_norm: 是否使用批归一化
        """
        super(ImprovedCVAE, self).__init__()

        self.image_size = image_size
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.use_batch_norm = use_batch_norm

        # ===== 编码器 Encoder =====
        # 输入 = 图像像素 + one-hot 标签
        encoder_layers = []
        input_dim = image_size + num_classes
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(input_dim, h_dim))
            if use_batch_norm:
                encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(nn.LeakyReLU(0.2))
            encoder_layers.append(nn.Dropout(0.2))  # 防止过拟合
            input_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)

        # 计算潜在分布的均值 μ 和方差 log(σ^2)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_log_var = nn.Linear(hidden_dims[-1], latent_dim)

        # ===== 解码器 Decoder =====
        # 输入 = z (潜在向量) + one-hot 标签
        decoder_layers = []
        input_dim = latent_dim + num_classes
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(input_dim, h_dim))
            if use_batch_norm:
                decoder_layers.append(nn.BatchNorm1d(h_dim))
            decoder_layers.append(nn.LeakyReLU(0.2))
            decoder_layers.append(nn.Dropout(0.2))
            input_dim = h_dim
        self.decoder = nn.Sequential(*decoder_layers)
        self.final_layer = nn.Linear(hidden_dims[0], image_size)

    def encode(self, x, c):
        """编码器: 将图像和类别条件输入，输出潜在分布参数 μ 和 log_var"""
        x = x.view(-1, self.image_size)  # 展平图像
        inputs = torch.cat([x, c], dim=1)  # 拼接 one-hot 标签
        h = self.encoder(inputs)
        return self.fc_mu(h), self.fc_log_var(h)

    def reparameterize(self, mu, log_var):
        """
        采样潜在向量 z
        使用 reparameterization trick: z = μ + σ * ε, ε ~ N(0,1)
        """
        std = torch.exp(0.5 * log_var)  # σ = exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        """解码器: 将 z 与 one-hot 标签拼接，生成图像"""
        inputs = torch.cat([z, c], dim=1)
        h = self.decoder(inputs)
        return torch.sigmoid(self.final_layer(h))  # 输出 [0,1] 概率图像

    def forward(self, x, c):
        """完整前向过程: x,c → μ,log_var → z → 重构图像"""
        mu, log_var = self.encode(x, c)
        z = self.reparameterize(mu, log_var)
        return self.decode(z, c), mu, log_var


def loss_function_improved(recon_x, x, mu, log_var, beta=1.0, reconstruction_loss_type='bce'):
    """
    CVAE 损失函数: 重构损失 + KL 散度
    :param recon_x: 重构图像
    :param x: 原始输入
    :param mu, log_var: 编码器输出的潜在分布参数
    :param beta: KL 散度权重 (beta-VAE)
    :param reconstruction_loss_type: 可选 'bce' 或 'mse'
    """
    batch_size = x.size(0)

    # 重构损失
    if reconstruction_loss_type == 'bce':
        recon_loss = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    else:  # mse
        recon_loss = F.mse_loss(recon_x, x.view(-1, 784), reduction='sum')

    # KL 散度损失
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

    # 总损失
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss / batch_size, kl_loss / batch_size


class WarmupScheduler:
    """KL 散度权重预热器: 从小逐渐增加 beta，避免模型初期训练不稳定"""

    def __init__(self, n_epochs=10, start_beta=0.0, end_beta=1.0):
        self.n_epochs = n_epochs
        self.start_beta = start_beta
        self.end_beta = end_beta

    def get_beta(self, epoch):
        if epoch >= self.n_epochs:
            return self.end_beta
        return self.start_beta + (self.end_beta - self.start_beta) * (epoch / self.n_epochs)


# ============================
#      训练与测试函数
# ============================

def train_improved(model, device, train_loader, optimizer, epoch, beta=1.0):
    """训练一个 epoch"""
    model.train()
    train_loss, train_recon_loss, train_kl_loss = 0, 0, 0

    for batch_idx, (data, labels) in enumerate(train_loader):
        data, labels = data.to(device), labels.to(device)
        labels_onehot = F.one_hot(labels, num_classes=10).float()

        optimizer.zero_grad()
        recon_batch, mu, log_var = model(data, labels_onehot)
        loss, recon_loss, kl_loss = loss_function_improved(recon_batch, data, mu, log_var, beta)
        loss.backward()

        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        train_loss += loss.item()
        train_recon_loss += recon_loss.item()
        train_kl_loss += kl_loss.item()

        if batch_idx % 100 == 0:
            print(f'Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}]'
                  f' Loss: {loss.item() / len(data):.4f}'
                  f' Recon: {recon_loss.item():.4f} KL: {kl_loss.item():.4f} Beta: {beta:.4f}')

    avg_loss = train_loss / len(train_loader.dataset)
    print(f'====> Epoch {epoch} Avg loss: {avg_loss:.4f}')
    return avg_loss, train_recon_loss / len(train_loader), train_kl_loss / len(train_loader)


def test_improved(model, device, test_loader, beta=1.0):
    """测试函数"""
    model.eval()
    test_loss, test_recon_loss, test_kl_loss = 0, 0, 0
    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)
            labels_onehot = F.one_hot(labels, num_classes=10).float()
            recon_batch, mu, log_var = model(data, labels_onehot)
            loss, recon_loss, kl_loss = loss_function_improved(recon_batch, data, mu, log_var, beta)
            test_loss += loss.item()
            test_recon_loss += recon_loss.item()
            test_kl_loss += kl_loss.item()

    avg_loss = test_loss / len(test_loader.dataset)
    print(f'====> Test Loss: {avg_loss:.4f}')
    return avg_loss, test_recon_loss / len(test_loader), test_kl_loss / len(test_loader)

# ============================
#      绘图与可视化函数
# ============================

def plot_training_curves(history, save_path='training_curves_improved.png'):
    """绘制详细的训练曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 总损失
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0, 0].plot(epochs, history['test_loss'], 'r-', label='Test Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 重构损失
    axes[0, 1].plot(epochs, history['train_recon'], 'b-', label='Train Recon')
    axes[0, 1].plot(epochs, history['test_recon'], 'r-', label='Test Recon')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Reconstruction Loss')
    axes[0, 1].set_title('Reconstruction Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # KL 散度
    axes[1, 0].plot(epochs, history['train_kl'], 'b-', label='Train KL')
    axes[1, 0].plot(epochs, history['test_kl'], 'r-', label='Test KL')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('KL Divergence')
    axes[1, 0].set_title('KL Divergence')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Beta 调度
    axes[1, 1].plot(epochs, history['beta'], 'g-', label='Beta')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Beta Value')
    axes[1, 1].set_title('Beta (KL Weight) Schedule')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Training curves saved to {save_path}')
    plt.show()


def generate_digits(model, device, num_samples=10):
    """生成数字"""
    model.eval()
    with torch.no_grad():
        generated_images = []
        for digit in range(10):
            labels = torch.zeros(num_samples, 10).to(device)
            labels[:, digit] = 1
            z = torch.randn(num_samples, model.latent_dim).to(device)
            samples = model.decode(z, labels)
            generated_images.append(samples.cpu())
        return torch.cat(generated_images, dim=0)


def visualize_generation(model, device, save_path='generated_improved.png'):
    """可视化生成结果"""
    images = generate_digits(model, device, num_samples=10)
    images = images.view(-1, 28, 28).numpy()
    
    fig, axes = plt.subplots(10, 10, figsize=(12, 12))
    fig.suptitle('Generated Handwritten Digits (Rows: 0-9)', fontsize=16)
    
    for i in range(10):
        for j in range(10):
            axes[i, j].imshow(images[i * 10 + j], cmap='gray')
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].text(-2, 14, f'{i}', fontsize=14, ha='right', va='center')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Generated images saved to {save_path}')
    plt.show()


def main_improved():
    """改进的主函数"""
    # 超参数
    batch_size = 128
    epochs = 50  # 增加训练轮次
    learning_rate = 1e-3
    latent_dim = 32  # 增加潜在维度
    hidden_dims = [512, 256]  # 更深的网络
    use_warmup = True  # 使用 KL 预热
    warmup_epochs = 10
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 数据加载
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # 创建模型
    model = ImprovedCVAE(
        image_size=784,
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
        num_classes=10,
        use_batch_norm=True
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # KL 预热调度器
    warmup_scheduler = WarmupScheduler(n_epochs=warmup_epochs) if use_warmup else None
    
    print(f'\nModel Architecture:')
    print(model)
    print(f'\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # 训练历史
    history = {
        'train_loss': [], 'test_loss': [],
        'train_recon': [], 'test_recon': [],
        'train_kl': [], 'test_kl': [],
        'beta': []
    }
    
    print('\n' + '='*70)
    print('Starting Training with Improvements...')
    print('='*70 + '\n')
    
    best_loss = float('inf')
    
    for epoch in range(1, epochs + 1):
        # 获取当前 beta
        if use_warmup:
            beta = warmup_scheduler.get_beta(epoch)
        else:
            beta = 1.0
        
        # 训练和测试
        train_loss, train_recon, train_kl = train_improved(
            model, device, train_loader, optimizer, epoch, beta
        )
        test_loss, test_recon, test_kl = test_improved(
            model, device, test_loader, beta
        )
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['train_recon'].append(train_recon)
        history['test_recon'].append(test_recon)
        history['train_kl'].append(train_kl)
        history['test_kl'].append(test_kl)
        history['beta'].append(beta)
        
        # 学习率调度
        scheduler.step(test_loss)
        
        # 保存最佳模型
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), 'cvae_mnist_best.pth')
            print(f'>>> Best model saved (loss: {best_loss:.4f})')
        
        # 定期可视化
        if epoch % 10 == 0:
            visualize_generation(model, device, f'generated_epoch_{epoch}.png')
        
        print()
    
    # 绘制训练曲线
    plot_training_curves(history)
    
    # 保存最终模型
    torch.save(model.state_dict(), 'cvae_mnist_final.pth')
    print('\nFinal model saved to cvae_mnist_final.pth')
    
    # 最终生成
    print('\n' + '='*70)
    print('Generating Final Results...')
    print('='*70 + '\n')
    
    visualize_generation(model, device, 'generated_final.png')
    
    print('\nTraining Complete!')
    print(f'Best test loss: {best_loss:.4f}')

if __name__ == '__main__':
    main_improved()
