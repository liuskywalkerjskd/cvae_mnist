import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from cvae_mnist import ImprovedCVAE  # 直接复用模型定义


def load_model(model_path, device, latent_dim=32, hidden_dims=[512, 256], num_classes=10):
    """加载已训练的CVAE模型"""
    model = ImprovedCVAE(
        image_size=784,
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
        num_classes=num_classes,
        use_batch_norm=True
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Model loaded from {model_path}")
    return model


def generate_digit(model, device, digit, num_samples=10, save_path=None):
    """
    生成指定数字的手写体图片
    :param model: 已加载的CVAE模型
    :param device: 运行设备
    :param digit: 需要生成的数字 (0-9)
    :param num_samples: 每个类别生成的样本数量
    :param save_path: 保存路径 (默认为 None 表示不保存)
    """
    with torch.no_grad():
        labels = torch.zeros(num_samples, 10).to(device)
        labels[:, digit] = 1
        z = torch.randn(num_samples, model.latent_dim).to(device)
        samples = model.decode(z, labels).cpu()

        images = samples.view(-1, 28, 28).numpy()

        fig, axes = plt.subplots(1, num_samples, figsize=(num_samples, 1.5))
        for i in range(num_samples):
            axes[i].imshow(images[i], cmap="gray")
            axes[i].axis("off")
        plt.suptitle(f"Generated digit: {digit}", fontsize=14)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Generated digit {digit} saved to {save_path}")
        plt.show()


if __name__ == "__main__":
    # 配置参数
    model_path = "cvae_mnist_best.pth"  # 训练得到的权重
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    model = load_model(model_path, device)

    # 示例: 生成数字 7 的手写体
    generate_digit(model, device, digit=7, num_samples=10, save_path="generated_digit_7.png")
