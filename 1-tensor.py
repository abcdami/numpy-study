import numpy as np

print("=== Abcdami Real Deep Learning Scenario Practice ===")

# Scenario: CIFAR-10 image classification
batch_size = 16
height, width = 32, 32
channels = 3
num_classes = 10

# 1. Generate input data
images = np.random.randint(0, 255, (batch_size, channels, height, width))
labels = np.random.randint(0, num_classes, batch_size)

print(f"Input images: {images.shape}")
print(f"Labels: {labels.shape}")

# 2. One-hot encoding
one_hot_labels = np.eye(num_classes)[labels]
print(f"One-hot labels: {one_hot_labels.shape}")

# 3. Data normalization
normalized_images = images.astype(np.float32) / 255.0
print(f"Normalized range: {normalized_images.min():.3f} ~ {normalized_images.max():.3f}")

# 4. Batch statistics
batch_mean = np.mean(normalized_images, axis=(2, 3), keepdims=True)  # Per-channel mean
batch_std = np.std(normalized_images, axis=(2, 3), keepdims=True)    # Per-channel std
print(f"Batch mean shape: {batch_mean.shape}")
print(f"Batch std shape: {batch_std.shape}")

# 5. Batch normalization
batch_normalized = (normalized_images - batch_mean) / (batch_std + 1e-8)
print(f"After batch norm: mean={np.mean(batch_normalized):.6f}, std={np.std(batch_normalized):.6f}")


print("\n=== Tensor Mastery Checklist ===")
print("✅ 0D (Scalar): Loss values, learning rates")  
print("✅ 1D (Vector): Features, biases, probability distributions")
print("✅ 2D (Matrix): Weights, batch data") 
print("✅ 3D: Grayscale image batches")
print("✅ 4D: Color image batches")
print("✅ Transformations: Preprocessing, normalization, reshaping")