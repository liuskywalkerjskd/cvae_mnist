# CVAE-MNIST (Improved Conditional Variational Autoencoder)

[English Version](README_EN.md)

本项目实现了一个 **改进的条件变分自编码器 (Conditional Variational Autoencoder, CVAE)**，在 MNIST 手写数字数据集上进行训练，并根据输入类别条件生成对应的手写数字。

## ✨ What's new

- 使用 **条件生成**：可指定生成数字类别
- 引入 **KL 散度预热 (Warmup)**，训练更加稳定
- 网络结构更深，支持 **Batch Normalization** 和 **Dropout**
- 支持 **二值交叉熵 (BCE)** 和 **均方误差 (MSE)** 重构损失
- 自动绘制 **训练曲线**（Loss, Recon, KL, Beta）
- 定期保存 **生成可视化结果**

## 📦 环境依赖

见 [requirements.txt](requirements.txt)

## 🚀 快速开始

1. 克隆本仓库：

   ```bash
   git clone https://github.com/yourusername/cvae-mnist.git
   cd cvae-mnist
   ```
2. 安装依赖：

   ```bash
   pip install -r requirements.txt
   ```
3. 运行训练：

   ```bash
   python cvae_mnist.py
   ```

   程序会自动下载 MNIST 数据集并开始训练。

## 📊 结果展示

训练完成后，模型会在 `generated_final.png` 中生成 0~9 手写数字：

```sql
Rows: 0-9
Each row shows generated samples for a specific digit
```

训练曲线会保存为 `training_curves_improved.png`。

## 🔮 推理与生成

训练完成后，可以使用 `inference.py` 脚本加载训练好的模型并生成指定数字：

```bash
python inference.py
```

默认会生成数字 **7** 的手写体，保存到 `generated_digit_7.png`。

你可以修改 `inference.py` 中的参数：

```python
generate_digit(model, device, digit=3, num_samples=15, save_path="digit3.png")
```

即可生成 **15 张数字 3** 的图片。

## 📁 文件结构

```bash
├── cvae_mnist.py            # 主程序
├── requirements.txt         # 依赖
├── README.md                # 中文使用说明
├── README_EN.md             # 英文使用说明
├── data/                    # MNIST 数据集缓存
├── generated_epoch_*.png    # 定期保存的生成图像
└── cvae_mnist_best.pth      # 最佳模型权重
```

## 📖 引用

[1] Sohn, Kihyuk, Honglak Lee, and Xinchen Yan. *"Learning Structured Output Representation using Deep Conditional Generative Models."* NeurIPS 2015.

## 📝 License

MIT License
