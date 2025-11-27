# CVAE-MNIST (Improved Conditional Variational Autoencoder)

[中文版](README.md)

This project implements an **Improved Conditional Variational Autoencoder (CVAE)**, trained on the MNIST handwritten digit dataset, capable of generating handwritten digits based on specified class conditions.

## ✨ What's New

- **Conditional generation**: Generate specific digit classes
- **KL divergence warmup**: More stable training
- Deeper network architecture with **Batch Normalization** and **Dropout**
- Support for both **Binary Cross-Entropy (BCE)** and **Mean Squared Error (MSE)** reconstruction losses
- Automatic plotting of **training curves** (Loss, Recon, KL, Beta)
- Periodic saving of **generated visualization results**

## 📦 Requirements

See [requirements.txt](requirements.txt)

## 🚀 Quick Start

1. Clone this repository:

   ```bash
   git clone https://github.com/yourusername/cvae-mnist.git
   cd cvae-mnist
   ```
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
3. Run training:

   ```bash
   python cvae_mnist.py
   ```

   The program will automatically download the MNIST dataset and start training.

## 📊 Results

After training, the model will generate handwritten digits 0-9 in `generated_final.png`:

```sql
Rows: 0-9
Each row shows generated samples for a specific digit
```

Training curves will be saved as `training_curves_improved.png`.

## 🔮 Inference and Generation

After training, you can use the `inference.py` script to load the trained model and generate specific digits:

```bash
python inference.py
```

By default, it generates handwritten digit **7** and saves it to `generated_digit_7.png`.

You can modify the parameters in `inference.py`:

```python
generate_digit(model, device, digit=3, num_samples=15, save_path="digit3.png")
```

This will generate **15 images of digit 3**.

## 📁 File Structure

```bash
├── cvae_mnist.py            # Main program
├── requirements.txt         # Dependencies
├── README.md                # Chinese documentation
├── README_EN.md             # English documentation
├── data/                    # MNIST dataset cache
├── generated_epoch_*.png    # Periodically saved generated images
└── cvae_mnist_best.pth      # Best model weights
```

## 📖 References

[1] Sohn, Kihyuk, Honglak Lee, and Xinchen Yan. *"Learning Structured Output Representation using Deep Conditional Generative Models."* NeurIPS 2015.

## 📝 License

MIT License
