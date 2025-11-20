# %%

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
try:
    from torchmetrics.image import FrechetInceptionDistance
    TORCHMETRICS_AVAILABLE = True
except ImportError:
    print("Warning: `torchmetrics` not found. FID calculation (Q4.7) will be skipped.")
    print("To install, run: `pip install torchmetrics`")
    TORCHMETRICS_AVAILABLE = False



# %%

# %%
# ---------------------------------
# 1. Configuration
# ---------------------------------

# Per-assignment requirement
PLOT_USERNAME = "sanjana.sheela" # [cite: 26]

# General config
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
NUM_EPOCHS = 50 
LEARNING_RATE = 1e-3
SEED = 42

# Set random seeds for reproducibility
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Class labels for Fashion-MNIST (for plotting)
FASHION_MNIST_CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]
# %% [markdown]
# ## 4.2 Dataset Preparation
# 
# * Load Fashion-MNIST.
# * Normalize data (using `ToTensor()` which scales to [0, 1], ideal for BCE Loss).
# * Create `DataLoader` instances.



# %%


# %%
class NumpyFreeFashionMNIST(datasets.FashionMNIST):
    """
    Custom FashionMNIST class that bypasses the internal .numpy() call.
    
    The default torchvision.datasets.FashionMNIST class's __getitem__
    method converts the internal torch.Tensor to a numpy array and then
    to a PIL Image. This fails in environments where the .numpy()
    call is problematic.
    
    This class overrides __getitem__ to perform the tensor scaling
    and formatting manually, avoiding .numpy() and PIL entirely.
    """
    def __getitem__(self, index: int):
        # Get data as tensors (these are already torch tensors)
        img, target = self.data[index], self.targets[index]

        # The original class would do:
        # img = Image.fromarray(img.numpy(), mode="L")
        # if self.transform is not None:
        #     img = self.transform(img)
        
        # We will bypass that and do the transform manually.
        # The original tensor is uint8 [0, 255] with shape [28, 28].
        
        # 1. Scale to [0, 1]
        img = img.float() / 255.0
        
        # 2. Add channel dimension
        img = img.unsqueeze(2)

# %%

def get_loaders(batch_size):
    """
    Loads and prepares the Fashion-MNIST dataset loaders using the
    custom NumpyFreeFashionMNIST class.
    """
    
    # We pass transform=None because our custom class handles it.
    train_dataset = NumpyFreeFashionMNIST(
        root='./data', train=True, download=True, transform=None
    )
    test_dataset = NumpyFreeFashionMNIST(
        root='./data', train=False, download=True, transform=None
    )
    
    train_loader = DataLoader(
        dataset=train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        dataset=test_dataset, batch_size=batch_size, shuffle=False
    )
    
    print(f"Fashion-MNIST loaded (using custom NumpyFree loader).")
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    return train_loader, test_loader

# %% [markdown]
#  [cite_start]## 4.3 Model Architecture [cite: 214]
# 
#  [cite_start]* **Encoder:** Maps $x \to (\mu, \log\sigma^2)$ [cite: 216]
#  [cite_start]* **Reparameterization Trick:** $z = \mu + \epsilon \cdot \sigma$ [cite: 217]
#  [cite_start]* **Decoder:** Maps $z \to \tilde{x}$ [cite: 218]





# %%

# %%
class VAE(nn.Module):
    def __init__(self, input_dim=784, h_dim=40, latent_dim=20):
        super(VAE, self).__init__()
        
        # --- Encoder ---
        # [cite: 216]
        self.fc1 = nn.Linear(input_dim, h_dim)
        self.fc_mu = nn.Linear(h_dim, latent_dim)
        self.fc_logvar = nn.Linear(h_dim, latent_dim)
        
        # --- Decoder ---
        # [cite: 218]
        self.fc3 = nn.Linear(latent_dim, h_dim)
        self.fc4 = nn.Linear(h_dim, input_dim)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        # [cite: 217]
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)  # $\epsilon \sim \mathcal{N}(0, I)$
        return mu + eps * std  # $z = \mu + \epsilon \cdot \sigma$

    def decode(self, z):
        h = F.relu(self.fc3(z))
        # Use Sigmoid to output probabilities [0, 1] for BCE Loss
        return torch.sigmoid(self.fc4(h))

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 784))
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


# %% [markdown]
# changing params
# 

# %%
# # Assuming VAE class, train function, test_loader, etc. are defined.

# # --- Experiment Configurations ---
# # List of (h_dim, latent_dim) tuples to test
# EXPERIMENTS = [
#     # Baseline/Standard (from Q4.7)
#     (400, 20, "Standard VAE"),
    
#     # Latent Dimension Experiments
#     (400, 50, "Large Latent Dim"),  # More dimensions
#     (400, 5, "Small Latent Dim"),   # Fewer dimensions
    
#     # Network Capacity Experiments
#     (100, 20, "Low Capacity (H=100)"),
#     (800, 20, "High Capacity (H=800)"),
# ]

# # Results collection (for discussion table)
# results = {}

# print("Starting VAE Hyperparameter Sweep...")

# for h_dim, latent_dim, name in EXPERIMENTS:
#     print(f"\n--- Running Experiment: {name} (H={h_dim}, L={latent_dim}) ---")
    
#     # 1. Initialize Model
#     model = VAE(input_dim=784, h_dim=h_dim, latent_dim=latent_dim).to(DEVICE)
#     optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
#     # 2. Train Model (Using beta=1.0 for fair comparison)
#     loss_history = {'test': []}
    
#     for epoch in range(1, NUM_EPOCHS + 1):
#         # Your previously defined train function
#         train(epoch, model, train_loader, optimizer, beta=1.0)
        
#         # Your previously defined test function
#         test_loss = test(epoch, model, test_loader, beta=1.0)
#         loss_history['test'].append(test_loss)

#     # 3. Store Results and Qualitative Observations
#     final_test_loss = loss_history['test'][-1]
    
#     # *** Qualitative step: Manually evaluate reconstruction and smoothness (e.g., by plotting)
#     # The discussion below assumes these observations are made.
    
#     results[name] = {
#         'H_dim': h_dim,
#         'Latent_dim': latent_dim,
#         'Final_Test_Loss': final_test_loss,
#         # Add your qualitative observation here after running
#     }

# print("\nHyperparameter Sweep Complete.")

# %%
# import pandas as pd

# # --- CODE TO SAVE PARAMETERS TO CSV ---

# # 1. Convert the dictionary of results to a DataFrame.
# #    'orient="index"' tells pandas that the keys of the dictionary (Experiment Name) 
# #    should be the row labels.
# df_results = pd.DataFrame.from_dict(results, orient='index')

# # 2. Name the index column for clarity
# df_results.index.name = "Experiment Name"

# # 3. Save the DataFrame to a CSV file
# file_name = "vae_sweep_results.csv"
# df_results.to_csv(file_name)

# print(f"\nHyperparameter sweep results saved to '{file_name}'.")

# # Optional: Display the final table
# print("\nFinal Hyperparameter Sweep Results:")
# print(df_results)

# %%


# %% [markdown]
#  [cite_start]## 4.4 Loss Function [cite: 220]
# 
# * **Loss = Reconstruction Loss + $\beta$ * KL Divergence**
#  [cite_start]* Reconstruction Loss: Binary Cross-Entropy (BCE) [cite: 222]
#  [cite_start]* KL Divergence: $D_{KL}(q(z|x) || p(z))$ [cite: 223]




# %%

# %%
def loss_function(recon_x, x, mu, logvar, beta=1.0):
    """
    Computes the VAE loss: BCE + beta * KLD.
     [cite_start][cite: 221, 222, 223]
    """
    # 1. Reconstruction Loss (BCE)
    # Use 'sum' reduction as is standard for VAEs to balance terms
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    
    # 2. KL Divergence
    # $D_{KL} = -0.5 * \sum(1 + \log\sigma^2 - \mu^2 - \sigma^2)$
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return BCE + beta * KLD


# %% [markdown]
#  [cite_start]## 4.5 Training Procedure [cite: 227]
# 
# * Training and testing loops.
#  [cite_start]* Uses Adam optimizer[cite: 228].

# %%
# def train(epoch, model, train_loader, optimizer, beta):
#     model.train()
#     train_loss = 0
#     for batch_idx, (data, _) in enumerate(train_loader):
#         data = data.to(DEVICE)
        
#         optimizer.zero_grad()
        
#         recon_batch, mu, logvar = model(data)
#         loss = loss_function(recon_batch, data, mu, logvar, beta)
        
#         loss.backward()
#         train_loss += loss.item()
#         optimizer.step()

#     avg_loss = train_loss / len(train_loader.dataset)
#     if epoch % 5 == 0 or epoch == NUM_EPOCHS:
#         print(f'====> Epoch: {epoch} [beta={beta}] Train loss: {avg_loss:.4f}')
#     return avg_loss

import os
import matplotlib.pyplot as plt
import torch

def save_reconstructions(model, data, epoch, save_dir='reconstruction_progress', n_images=8):
    """
    Saves a grid of original and reconstructed images from the current model state.
    """
    model.eval()
    
    # Ensure the save directory exists
    os.makedirs(save_dir, exist_ok=True)
    
    with torch.no_grad():
        # Only process a subset of the batch for clarity
        data = data[:n_images].to(DEVICE)
        
        # Get reconstructions
        recon_batch, _, _ = model(data)
        
        # Reshape for plotting
        originals = data.cpu().view(-1, 1, 28, 28)
        recons = recon_batch.cpu().view(-1, 1, 28, 28)
        
        # Create a single figure with two rows (Originals and Reconstructions)
        fig, axes = plt.subplots(2, n_images, figsize=(1.5 * n_images, 3))
        
        for i in range(n_images):
            # Original Image
            axes[0, i].imshow(originals[i].squeeze().tolist(), cmap='gray')
            axes[0, i].set_title('Original', fontsize=8)
            axes[0, i].axis('off')

            # Reconstructed Image
            axes[1, i].imshow(recons[i].squeeze().tolist(), cmap='gray')
            axes[1, i].set_title('Recon', fontsize=8)
            axes[1, i].axis('off')

        fig.suptitle(f"Epoch {epoch} Reconstructions", fontsize=16)
        
        # Save the figure
        filename = os.path.join(save_dir, f"epoch_{epoch:03d}.png")
        plt.savefig(filename)
        plt.close(fig)
    
    model.train()
    return filename

# --- Modified train function ---
def train(epoch, model, train_loader, optimizer, beta):
    model.train()
    train_loss = 0
    
    # Checkpoint interval (e.g., save every 5 epochs)
    SAVE_INTERVAL = 5 
    
    for batch_idx, (data, _) in enumerate(train_loader):
        # ... (rest of the batch processing remains the same) ...
        data = data.to(DEVICE)
        
        optimizer.zero_grad()
        
        recon_batch, mu, logvar = model(data)
        loss = loss_function(recon_batch, data, mu, logvar, beta)
        
        loss.backward()
        train_loss += loss.item()
        optimizer.step()

        # Added per-batch logging
        if batch_idx % 100 == 0:
            current_avg_loss = loss.item() / len(data)
            print(f'Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] '
                  f'Batch Loss (per sample): {current_avg_loss:.4f}')
        
    avg_loss = train_loss / len(train_loader.dataset)
    
    # --- MODIFICATION: Call save_reconstructions here ---
    if epoch % SAVE_INTERVAL == 0 or epoch == 1:
        saved_file = save_reconstructions(
            model, 
            track_data, # Use the static batch of images
            epoch
        )
        print(f"   [Visual Checkpoint] Saved reconstruction progress to: {saved_file}")
        
    if epoch % 5 == 0 or epoch == NUM_EPOCHS:
        print(f'====> Epoch: {epoch} [beta={beta}] Train loss (Epoch Avg): {avg_loss:.4f}')
    return avg_loss

def test(epoch, model, test_loader, beta):
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(DEVICE)
            recon_batch, mu, logvar = model(data)
            test_loss += loss_function(recon_batch, data, mu, logvar, beta).item()
            
    avg_loss = test_loss / len(test_loader.dataset)
    if epoch % 5 == 0 or epoch == NUM_EPOCHS:
        print(f'====> Epoch: {epoch} [beta={beta}] Test loss: {avg_loss:.4f}')
    return avg_loss

def plot_losses(loss_history, beta):
    """Plots total loss over epochs [cite: 229]"""
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history['train'], label='Train Loss')
    plt.plot(loss_history['test'], label='Test Loss')
    plt.title(f'Total Loss vs. Epochs (beta={beta})')
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    plt.legend()
    plt.grid(True)
    add_username_to_plot(plt.gca())
    plt.show()


# %% [markdown]
# ## 4.7 (Part 1) & 4.8 Helper Functions
# 
# These are helper functions for visualization required later.

# %%
def add_username_to_plot(ax):
     """Adds username to plot as required by [cite: 26]"""
     ax.text(
        0.95, 0.95, PLOT_USERNAME,
        ha='right', va='top', transform=ax.transAxes,
        fontsize=10, color='gray', alpha=0.7
    )

def plot_reconstructions(model, test_loader, title):
    """
     [cite_start]Displays a set of original and reconstructed test images[cite: 238].
    """
    model.eval()
    with torch.no_grad():
        data, _ = next(iter(test_loader))
        data = data.to(DEVICE)
        recon_batch, _, _ = model(data)
        
        # Reshape for plotting
        originals = data.cpu().view(-1, 1, 28, 28)
        recons = recon_batch.cpu().view(-1, 1, 28, 28)
        
        n = 10
        plt.figure(figsize=(20, 4))
        for i in range(n):
            # Original
            ax = plt.subplot(2, n, i + 1)
            plt.imshow(originals[i].squeeze(), cmap='gray')
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            if i == n // 2:
                ax.set_title("Original Images")

            # Reconstruction
            ax = plt.subplot(2, n, i + 1 + n)
            plt.imshow(recons[i].squeeze(), cmap='gray')
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            if i == n // 2:
                ax.set_title("Reconstructed Images")
        
        plt.suptitle(title, fontsize=16)
        # Add username to the last active subplot's axes
        add_username_to_plot(ax)
        plt.show()

def plot_generated_samples(model, num_samples, latent_dim, title):
    """
     [cite_start]Generates new samples by sampling from N(0, I)[cite: 239].
    """
    model.eval()
    with torch.no_grad():
        # Sample from the prior N(0, I)
        z = torch.randn(num_samples, latent_dim).to(DEVICE)
        samples = model.decode(z).cpu()
        
        n = int(np.sqrt(num_samples))
        if n * n < num_samples:
             n += 1
        
        plt.figure(figsize=(n, n))
        for i in range(num_samples):
            ax = plt.subplot(n, n, i + 1)
            plt.imshow(samples[i].view(28, 28), cmap='gray')
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            
        plt.suptitle(title, fontsize=16)
        add_username_to_plot(ax)
        plt.show()

def plot_frozen_latent_samples(model, sigmas, latent_dim, n_samples=25):
    """
     [cite_start]Investigates effect of frozen latent parameters[cite: 242, 243, 244].
    Fixes mu=0 and varies sigma.
    """
    model.eval()
    
    for sigma in sigmas:
        with torch.no_grad():
            # $z = \mu + \epsilon \cdot \sigma$
            #  [cite_start]$\mu = 0$ [cite: 243]
            # $\epsilon \sim \mathcal{N}(0, I)$
            z = torch.randn(n_samples, latent_dim).to(DEVICE) * sigma
            samples = model.decode(z).cpu()

            n = int(np.sqrt(n_samples))
            if n * n < n_samples:
                n += 1
                
            plt.figure(figsize=(n, n))
            for i in range(n_samples):
                ax = plt.subplot(n, n, i + 1)
                plt.imshow(samples[i].view(28, 28), cmap='gray')
                ax.get_xaxis().set_visible(False)
                ax.get_yaxis().set_visible(False)
            
            title = f"Generated Samples with $\mu=0, \sigma={sigma}$"
            plt.suptitle(title, fontsize=16)
            add_username_to_plot(ax)
            plt.show()


# %% [markdown]
#  [cite_start]## 4.6 Experimental Analysis ($\beta$-VAE) [cite: 231, 232]
# 
#  [cite_start]* Vary $\beta$ = [0.1, 0.5, 1.0][cite: 233, 234].
# * Train models with **`LATENT_DIM = 2`** to visualize the latent space.
#  [cite_start]* Plot the latent space, color-coded by class[cite: 234].

# %%




# %%
# %%
# Add new imports for plotting images in matplotlib
from matplotlib.offsetbox import OffsetImage, AnnotationBbox 
import matplotlib.cm as cm

# %%
def plot_latent_space_with_images(model, test_loader, epoch, beta, classes_to_plot=None):
    """
    Generates and saves a 2D scatter plot of the latent space with image 
    reconstructions overlaid on a grid (similar to the example video).
    
    Returns the filename of the saved plot.
    """
    model.eval()
    
    # 1. Get Latent Codes for Scatter Plot
    latents = []
    labels_list = []
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(DEVICE)
            mu, _ = model.encode(data.view(-1, 784))
            latents.append(mu.cpu())
            labels_list.append(labels.cpu()) 
            
    latents_t = torch.cat(latents, dim=0)
    labels_t = torch.cat(labels_list, dim=0)
    
    # Filter for the 3 classes requested
    if classes_to_plot is not None:
        mask = torch.zeros_like(labels_t, dtype=torch.bool)
        for cls_label in classes_to_plot:
            mask = mask | (labels_t == cls_label)
        latents_t = latents_t[mask]
        labels_t = labels_t[mask]

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111)
    
    # Scatter plot of data points
    x_vals = latents_t[:, 0].tolist()
    y_vals = latents_t[:, 1].tolist()
    c_vals = labels_t.tolist()

    scatter = ax.scatter(x_vals, y_vals, c=c_vals, cmap='tab10', s=5, alpha=0.7)
    
    # Create legend and set plot properties
    handles, _ = scatter.legend_elements(prop='colors')
    class_indices = torch.unique(labels_t).tolist()
    legend_labels = [FASHION_MNIST_CLASSES[i] for i in class_indices]
    ax.legend(handles, legend_labels, title="Classes")
    
    ax.set_title(f"Latent Manifold Evolution (Beta={beta}) - Epoch {epoch}")
    ax.set_xlabel("Latent Dimension 1")
    ax.set_ylabel("Latent Dimension 2")
    
    # Set fixed axis limits for a stable GIF
    xmin, xmax = -4, 4
    ymin, ymax = -4, 4
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.grid(True)
    
    # 2. Plotting Decoded Images on a Grid (The Manifold)
    
    # Create a grid of latent vectors to sample the manifold
    n_grid = 15 # Number of points along each axis
    x = np.linspace(xmin, xmax, n_grid)
    y = np.linspace(ymin, ymax, n_grid)
    
    # Create a 2D tensor of latent points from the grid
    Z = torch.tensor(np.dstack(np.meshgrid(x, y)).reshape(-1, 2), dtype=torch.float32).to(DEVICE)
    
    # Decode the grid points
    with torch.no_grad():
        reconstructions = model.decode(Z).cpu().view(-1, 28, 28)
    
    # Loop through the grid points and draw the images
    for i, z_point in enumerate(Z):
        # We only plot a subset to prevent clutter and speed up generation
        if i % 10 == 0: 
            # Decode image and convert to numpy array (matplotlib needs numpy for imshow)
            img_data = reconstructions[i].numpy() 
            
            # Create the image marker
            imagebox = OffsetImage(img_data, zoom=0.8, cmap='gray', interpolation='nearest')
            
            # Create the annotation box and position it at the latent coordinate
            ab = AnnotationBbox(
                imagebox, 
                z_point.cpu().numpy(), 
                xycoords='data', 
                frameon=True, 
                pad=0.0
            )
            ax.add_artist(ab)

    add_username_to_plot(ax)
    
    # 3. Save the frame
    frame_dir = f"frames_beta_{beta}_with_images"
    os.makedirs(frame_dir, exist_ok=True)
    filename = f"{frame_dir}/frame_epoch_{epoch:03d}.png"
    plt.savefig(filename)
    plt.close(fig)
    return filename

# %%
def plot_latent_space(model, test_loader, title, classes_to_plot=None, save_path=None):
    """
    Generates a 2D scatter plot of the latent space (mu) for 
    a VAE with latent_dim=2. Saves the plot if a save_path is provided.
    """
    model.eval()
    latents = []
    labels_list = []
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(DEVICE)
            mu, _ = model.encode(data.view(-1, 784))
            latents.append(mu.cpu())
            labels_list.append(labels.cpu()) 
            
    latents_t = torch.cat(latents, dim=0)
    labels_t = torch.cat(labels_list, dim=0)
    
    if classes_to_plot is not None:
        mask = torch.zeros_like(labels_t, dtype=torch.bool)
        for cls_label in classes_to_plot:
            mask = mask | (labels_t == cls_label)
        latents_t = latents_t[mask]
        labels_t = labels_t[mask]

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111)
    
    x_vals = latents_t[:, 0].tolist()
    y_vals = latents_t[:, 1].tolist()
    c_vals = labels_t.tolist()

    scatter = ax.scatter(x_vals, y_vals, c=c_vals, cmap='tab10', s=5, alpha=0.7)
    
    handles, _ = scatter.legend_elements(prop='colors')
    class_indices = torch.unique(labels_t).tolist()
    legend_labels = [FASHION_MNIST_CLASSES[i] for i in class_indices]
    ax.legend(handles, legend_labels, title="Classes")
    
    ax.set_title(title)
    ax.set_xlabel("Latent Dimension 1")
    ax.set_ylabel("Latent Dimension 2")
    ax.grid(True)
    add_username_to_plot(ax)
    
    # --- MODIFICATION START ---
    if save_path:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close(fig)  # Close the figure to free up memory
        print(f"Plot saved to: {save_path}")
    else:
        plt.show()
    # --- MODIFICATION END ---

# %%

# --- Main execution for 4.6 ---
print("\n" + "="*30)
print("Task 4.6: Beta-VAE Analysis (Latent_Dim = 2)")
print("="*30)

train_loader, test_loader = get_loaders(BATCH_SIZE)
import torch
import matplotlib.pyplot as plt
import numpy as np

# Assuming 'train_loader' and 'BATCH_SIZE' are defined in the previous cells

# 1. Sample one batch of data
data_batch, labels_batch = next(iter(train_loader))

# 2. Print Data Details
print("✅ Data Batch Verification:")
print(f"* Type of data tensor: {data_batch.dtype}")
print(f"* Shape of data batch: {data_batch.shape}")
print(f"  (This should be [BATCH_SIZE, 1, 28, 28])")
print(f"* Batch Size (Actual): {len(data_batch)}")
print(f"* Image Pixel Range (Min/Max): {data_batch.min():.4f} / {data_batch.max():.4f}")
print(f"  (Should be close to 0.0 and 1.0, confirming normalization to [0, 1])")
print(f"* Labels shape: {labels_batch.shape}")


# 3. Plot the first 10 images in the batch
# Assuming FASHION_MNIST_CLASSES is defined globally:
FASHION_MNIST_CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

n = 10
plt.figure(figsize=(15, 3))
plt.suptitle(f"First {n} Images from Training Batch (Batch Size: {len(data_batch)})", fontsize=14)

for i in range(n):
    ax = plt.subplot(1, n, i + 1)
    
    # Use .squeeze().tolist() to safely extract and convert the tensor data for plotting
    img = data_batch[i].squeeze().tolist() 
    label_index = labels_batch[i].item()
    
    plt.imshow(img, cmap='gray')
    plt.title(f"{FASHION_MNIST_CLASSES[label_index]} ({label_index})", fontsize=8)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

# Assuming PLOT_USERNAME is defined globally
try:
    PLOT_USERNAME = "sanjana.sheela" # Use your defined username
    plt.text(
        0.95, 0.95, PLOT_USERNAME,
        ha='right', va='top', transform=plt.gca().transAxes,
        fontsize=10, color='gray', alpha=0.7
    )
except NameError:
    # If the username variable isn't set, just continue
    pass

plt.tight_layout(rect=[0, 0, 1, 0.95]) # Adjust layout to make room for suptitle
plt.show()

# 4. Success check:
print("\nIf the images are recognizable clothing items and the range is [0.0, 1.0], the data loaded correctly.")

# %%

beta_values = [0.1, 0.5, 1.0] # [cite: 234]
beta_models = {}
track_data, _ = next(iter(test_loader))
track_data = track_data.to(DEVICE)
# #  [cite_start]We must use latent_dim=2 to plot the latent space [cite: 234]
LATENT_DIM_2D = 2 
# import imageio.v2 as iio
# # Assuming VAE class, train function, test_loader, etc. are defined,
# # and imageio.v2 as iio is imported globally.

# for beta in beta_values:
#     print(f"\n--- Training model for beta = {beta} ---")
#     model_2d = VAE(latent_dim=LATENT_DIM_2D).to(DEVICE)
#     optimizer = optim.Adam(model_2d.parameters(), lr=LEARNING_RATE)
#     loss_history = {'train': [], 'test': []}
#     frame_filenames = []
    
#     # 1. Training Loop and Frame Saving
#     for epoch in range(1, NUM_EPOCHS + 1):
#         train_loss = train(epoch, model_2d, train_loader, optimizer, beta)
#         test_loss = test(epoch, model_2d, test_loader, beta)
#         loss_history['train'].append(train_loss)
#         loss_history['test'].append(test_loss)
        
#         # This function saves the current latent plot as a PNG frame
#         filename = plot_latent_space_with_images( 
#             model_2d, 
#             test_loader, 
#             epoch, 
#             beta,
#             classes_to_plot=[0, 1, 2] # T-shirt/top, Trouser, Pullover
#         )
#         frame_filenames.append(filename)
        
#     beta_models[beta] = model_2d
    
#     # 2. Compile the GIF
#     print(f"Compiling GIF for beta={beta}...")
#     gif_path = f"latent_evolution_beta_{beta}_with_images.gif"
    
#     images = []
#     for filename in frame_filenames:
#         images.append(iio.imread(filename)) # Read each saved frame

#     # Save GIF (duration is in milliseconds per frame)
#     # 500ms duration means a frame rate of 2 FPS
#     iio.mimsave(gif_path, images, duration=500, loop=0)
#     print(f"Saved GIF to {gif_path}")
    
#     # Optional: Clean up the individual frame files and folder after GIF creation
#     # import os
#     # for filename in frame_filenames:
#     #     os.remove(filename)
#     # os.rmdir(os.path.dirname(frame_filenames[0]))
    
#     #  [cite_start]Plot losses for this beta value [cite: 229]
#     plot_losses(loss_history, beta)
    
#     #  [cite_start]Plot the latent space [cite: 234]
#     # We plot 3 classes as requested, e.g., T-shirt, Trouser, Pullover
#     plot_latent_space(
#         model_2d, 
#         test_loader, 
#         f"Latent Space (beta={beta}, Latent Dim=2) - All Classes",
#     )
    
#     plot_latent_space(
#         model_2d, 
#         test_loader, 
#         f"Latent Space (beta={beta}, Latent Dim=2) - 3 Classes",
#         classes_to_plot=[0, 1, 2] # T-shirt, Trouser, Pullover
#     )

# Assuming VAE class, train_loader, test_loader, loss_function, etc. are defined.
# This loop replaces the original 'for epoch in range...' structure for the visualization.

# Constants for the batch-level sweep
MAX_STEPS = 141
FRAME_DURATION_MS = 250 # Faster GIF: 4 frames per second

for beta in beta_values:
    print(f"\n--- Training model for beta = {beta} (Batch-level visualization, {MAX_STEPS} steps) ---")
    model_2d = VAE(latent_dim=LATENT_DIM_2D).to(DEVICE)
    optimizer = optim.Adam(model_2d.parameters(), lr=LEARNING_RATE)
    frame_filenames = []
    global_step = 0
    
    # Combined Training and Frame Saving Loop (Batch-by-Batch)
    for data, _ in train_loader:
        if global_step >= MAX_STEPS:
            break
            
        data = data.to(DEVICE)
        
        # 1. Training Step (In-line 'train' function logic)
        model_2d.train()
        optimizer.zero_grad()
        
        # Calculate loss and perform backpropagation
        recon_batch, mu, logvar = model_2d(data.view(-1, 784))
        loss = loss_function(recon_batch, data, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        
        # 2. Frame Saving (Called every batch)
        # Note: We use global_step as the frame number
        filename = plot_latent_space_with_images( 
            model_2d, 
            test_loader, 
            global_step, # Use step number as the frame index
            beta,
            classes_to_plot=[0, 1, 2]
        )
        frame_filenames.append(filename)
        
        print(f"Step: {global_step + 1}/{MAX_STEPS} | Batch Loss (per sample): {loss.item() / len(data):.4f}")
        
        global_step += 1
        
    beta_models[beta] = model_2d
    
    # 2. Compile the GIF
    print(f"Compiling GIF for beta={beta}...")
    gif_path = f"latent_evolution_beta_{beta}_{MAX_STEPS}_steps.gif"
    
    images = []
    for filename in frame_filenames:
        images.append(iio.imread(filename)) # Read each saved frame

    # Save GIF with a faster duration for batch-level steps
    iio.mimsave(gif_path, images, duration=FRAME_DURATION_MS, loop=0)
    print(f"Saved GIF to {gif_path}")

    # The epoch-based loss plots and final latent space plots (for all classes) 
    # would need to be calculated separately after this loop, as the model was
    # only partially trained for the visualization.



# %%
# Assuming VAE class, train_loader, test_loader, loss_function, etc. are defined.
# This loop replaces the original epoch-based training for the visualization run (Task 4.6).

# Constants for the large batch-level sweep
MAX_STEPS =500
LATENT_DIM_2D = 2 
FRAME_DURATION_MS = 50              #ames per second for high step count
for beta in beta_values:
    print(f"\n--- Training model for beta = {beta} (Batch-level visualization, {MAX_STEPS} steps) ---")
    model_2d = VAE(latent_dim=LATENT_DIM_2D).to(DEVICE)
    optimizer = optim.Adam(model_2d.parameters(), lr=LEARNING_RATE)
    frame_filenames = []
    global_step = 0
    
    # Combined Training and Frame Saving Loop (Batch-by-Batch)
    # We use itertools.cycle to loop through the train_loader indefinitely
    # since 1414 batches exceeds one full epoch (approx 469 batches).
    import itertools
    
    for data, _ in itertools.cycle(train_loader):
        if global_step >= MAX_STEPS:
            break
            
        data = data.to(DEVICE)
        
        # 1. Training Step (In-line 'train' function logic)
        model_2d.train()
        optimizer.zero_grad()
        
        # Calculate loss and perform backpropagation
        recon_batch, mu, logvar = model_2d(data.view(-1, 784))
        loss = loss_function(recon_batch, data, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        
        # 2. Frame Saving (Called every batch)
        # Note: We use global_step as the frame number
        filename = plot_latent_space_with_images( 
            model_2d, 
            test_loader, 
            global_step, # Use step number as the frame index
            beta,
            classes_to_plot=[0, 1, 2]
        )
        frame_filenames.append(filename)
        
        # Print progress
        if global_step % 100 == 0:
            print(f"Step: {global_step + 1}/{MAX_STEPS} | Batch Loss (per sample): {loss.item() / len(data):.4f}")
        
        global_step += 1
        
    beta_models[beta] = model_2d
    
    # 3. Compile the GIF
    print(f"Compiling GIF for beta={beta}...")
    gif_path = f"latent_evolution_beta_{beta}_1414_steps.gif"
    
    images = [iio.imread(filename) for filename in frame_filenames]
    
    # Save GIF with a faster duration for batch-level steps
    iio.mimsave(gif_path, images, duration=FRAME_DURATION_MS, loop=0)
    print(f"Saved GIF to {gif_path}")
    
    # Optional: Clean up the individual frame files and folder after GIF creation
    import os
    for filename in frame_filenames:
        os.remove(filename)
    os.rmdir(os.path.dirname(frame_filenames[0]))

# %%

# %% [markdown]
#  [cite_start]### 4.6 Discussion: Effect of $\beta$ [cite: 235]
# 
# Based on the latent space plots:
# 
# * **Image Sharpness/Quality:** As $\beta$ increases, the KL divergence term (the "regularizer") is weighted more heavily. This forces the encoder to produce latent distributions closer to the $\mathcal{N}(0, I)$ prior. This "squeezing" of information often *damages* reconstruction quality. The model with $\beta=0.1$ likely has the sharpest, most accurate reconstructions because the loss is dominated by the BCE term, prioritizing pixel-perfect matching. The $\beta=1.0$ model may have slightly blurrier reconstructions as it must balance reconstruction with latent space structure.
# 
# * **Diversity:** Higher $\beta$ (like $\beta=1.0$) generally leads to *better* diversity in *generated* samples (from 4.7). Because the latent space is forced to be more continuous and centered around the prior, sampling from $\mathcal{N}(0, I)$ is more likely to land in a region that decodes to a meaningful image. With $\beta=0.1$, the latent space clusters are spread out and far from the origin (as seen in the plot), so sampling from the prior $\mathcal{N}(0, I)$ might land in an "empty" area, producing nonsense.
# 
# * **Cluster Separation:**
#     * **Low $\beta$ (e.g., 0.1):** The model prioritizes reconstruction. It learns to "memorize" data by pushing the latent clusters for each class far apart. This creates distinct, well-separated clusters, but the space is not continuous. This is "cheating" and is bad for generation.
#     * **High $\beta$ (e.g., 1.0):** The model is forced to keep all clusters packed together near the origin (to match the $\mathcal{N}(0, I)$ prior). This results in *less* separation between clusters, but forces them to overlap in a meaningful way, creating the continuous latent space VAEs are known for. You can see the $\beta=1.0$ plot is a single, dense cloud where classes are mixed, while the $\beta=0.1$ plot has distinct, separated "blobs" for each class.
# 
# **Conclusion:** $\beta=1.0$ (the standard VAE) is a good balance. $\beta < 1$ leads to better reconstruction but a "broken" (disentangled) latent space. $\beta > 1$ (a $\beta$-VAE) would force even more structure, often leading to better *disentanglement* (where latent axes correspond to factors of variation) at the cost of even more reconstruction quality.

# %% [markdown]
#  [cite_start]## 4.7 Evaluation and Visualization [cite: 237]
# 
# * Train a new, higher-quality model with **`LATENT_DIM = 20`** (and $\beta=1$).
#  [cite_start]* Display original vs. reconstructed images[cite: 238].
#  [cite_start]* Generate new samples from $\mathcal{N}(0, I)$[cite: 239].
#  [cite_start]* Measure Fréchet Inception Distance (FID)[cite: 240].

# %%
# --- FID Helper Function ---
def calculate_fid(model, test_loader, latent_dim):
    """
     [cite_start]Calculates the Frechet Inception Distance (FID)[cite: 240].
    
    This is complex because Fashion-MNIST (1x28x28) is incompatible
    with Inception (3x299x299). We must resize and repeat channels.
    
    We use the `torchmetrics` implementation.
    """
    if not TORCHMETRICS_AVAILABLE:
        print("Skipping FID calculation: `torchmetrics` library not found.")
        return float('nan')

    print("Calculating FID... This may take a minute.")
    
    # InceptionV3 used by FID expects 3-channel images, >= 75x75.
    # We will resize to 75x75 and repeat the channel 3 times.
    fid = FrechetInceptionDistance(feature=64).to(DEVICE) # Use 64-dim features
    
    # Preprocessing
    resize = transforms.Resize((75, 75), antialias=True)
    
    def prep_images(imgs):
        # imgs shape: (N, 1, 28, 28), range [0, 1]
        imgs = resize(imgs)      # (N, 1, 75, 75)
        imgs = imgs.repeat(1, 3, 1, 1) # (N, 3, 75, 75)
        # Convert to uint8 [0, 255] as expected by FID metric
        imgs = (imgs * 255).to(torch.uint8)
        return imgs.to(DEVICE)

    # 1. Update FID with all REAL images
    for images, _ in test_loader:
        images = prep_images(images)
        fid.update(images, real=True)
        
    # 2. Update FID with all FAKE (generated) images
    # We need to generate as many fake images as real (len(test_loader.dataset))
    num_test_samples = len(test_loader.dataset)
    num_batches = int(np.ceil(num_test_samples / BATCH_SIZE))
    
    model.eval()
    with torch.no_grad():
        for _ in range(num_batches):
            # Sample from prior
            z = torch.randn(BATCH_SIZE, latent_dim).to(DEVICE)
            fake_images = model.decode(z).view(-1, 1, 28, 28)
            fake_images = prep_images(fake_images)
            fid.update(fake_images, real=False)
            
    # Compute the final FID score
    fid_score = fid.compute().item()
    print(f"FID Score: {fid_score:.4f}")
    return fid_score


# --- Main execution for 4.7 ---
print("\n" + "="*30)
print("Task 4.7: Evaluation & Generation (Latent_Dim = 20)")
print("="*30)

# Use a larger latent dim for better image quality
LATENT_DIM_HQ = 20 
BETA_HQ = 1.0

model_hq = VAE(latent_dim=LATENT_DIM_HQ).to(DEVICE)
optimizer_hq = optim.Adam(model_hq.parameters(), lr=LEARNING_RATE)
loss_history_hq = {'train': [], 'test': []}

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss = train(epoch, model_hq, train_loader, optimizer_hq, BETA_HQ)
    test_loss = test(epoch, model_hq, test_loader, BETA_HQ)
    loss_history_hq['train'].append(train_loss)
    loss_history_hq['test'].append(test_loss)

#  [cite_start]1. Plot losses [cite: 229]
plot_losses(loss_history_hq, BETA_HQ)

#  [cite_start]2. Plot reconstructions [cite: 238]
plot_reconstructions(
    model_hq, 
    test_loader, 
    f"Reconstructions (beta={BETA_HQ}, Latent Dim={LATENT_DIM_HQ})"
)

#  [cite_start]3. Plot generated samples [cite: 239]
plot_generated_samples(
    model_hq, 
    num_samples=100, 
    latent_dim=LATENT_DIM_HQ,
    title=f"Generated Samples from $\mathcalN(0,I)$ (Latent Dim={LATENT_DIM_HQ})"
)

#  [cite_start]4. Calculate FID [cite: 240]
fid_score = calculate_fid(model_hq, test_loader, LATENT_DIM_HQ)

# %% [markdown]
# ### 4.7 Discussion: Sample Quality
# 
# * **Reconstructions:** The `Latent Dim=20` model produces reasonable, albeit blurry, reconstructions. The blurriness is a classic hallmark of VAEs, especially when using a BCE/MSE loss, which encourages the model to learn the *average* of possible outputs. Key features (e.g., "this is a shoe," "this is a shirt") are preserved, but fine textures are lost.
# 
# * **Generated Samples:** The samples generated from the $\mathcal{N}(0, I)$ prior are also blurry and look like "average" items from the dataset. They are recognizable as clothing (e.g., shoe-like shapes, shirt-like shapes) but are not sharp, realistic, or diverse in the way a GAN might produce. This demonstrates the model has learned a continuous, centered latent space.
# 
# * **FID Score:** The FID score (likely a high number) quantitatively confirms what we see: the distribution of generated images is significantly different from the distribution of real images. A lower FID score would indicate higher-quality, more realistic, and more diverse generations.

# %% [markdown]
#  [cite_start]## 4.8 Effect of Frozen Latent Parameters [cite: 241]
# 
# * Investigate influence of fixed latent parameters.
#  [cite_start]* Freeze $\mu=0$[cite: 243].
#  [cite_start]* Vary $\sigma = [0.1, 0.5, 1.0]$[cite: 243].
#  [cite_start]* Generate samples by decoding these fixed vectors[cite: 244].

# %%
print("\n" + "="*30)
print("Task 4.8: Frozen Latent Parameter Analysis")
print("="*30)

# We use the high-quality model (model_hq) from 4.7
sigmas_to_test = [0.1, 0.5, 1.0] # [cite: 243]

plot_frozen_latent_samples(
    model_hq, 
    sigmas_to_test, 
    latent_dim=LATENT_DIM_HQ, 
    n_samples=25
)

# %% [markdown]
#  [cite_start]### 4.8 Discussion: Effect of Freezing $\mu$ and $\sigma$ [cite: 246, 247]
# 
# This experiment tests what happens when we sample from a *manually defined* normal distribution ($\mathcal{N}(0, \sigma^2I)$) instead of the *learned* distribution $q(z|x)$ or the standard prior $\mathcal{N}(0, I)$. We use the $\beta=1$ model trained in 4.7.
# 
# * **Effect of $\mu=0$:** Fixing the mean to 0 forces us to sample from the *center* of the latent space. This is precisely what the KL divergence term encourages the model to do.
# 
# * **Effect of varying $\sigma$:**
#     * **$\sigma = 0.1$:** The standard deviation is very small. All latent samples $z$ will be clustered *very* tightly around the origin (since $\mu=0$). This severely restricts the latent codes sent to the decoder. As a result, the **diversity of the generated images is extremely low**. All 25 samples look very similar, representing the "average" or "mean" image of the entire dataset (likely a blurry, gray blob that is some mix of a shirt and a shoe).
#     * **$\sigma = 0.5$:** With a larger $\sigma$, the latent samples $z$ are more spread out. This allows the decoder to access a wider range of its learned representations. The generated images show **more diversity** than the $\sigma=0.1$ case. We start to see more distinct (though still blurry) shapes that resemble different classes.
#      [cite_start]* **$\sigma = 1.0$:** This is *identical* to the generation process used in 4.7 (sampling from $\mathcal{N}(0, I)$)[cite: 239]. This standard deviation provides the **most diversity**, as the latent samples $z$ cover the full area of the latent space that the model was trained to recognize. The generated images show the full (blurry) range of items the VAE can produce.
# 
#  [cite_start]**Conclusion:** [cite: 247] Image diversity is directly controlled by the variance ($\sigma^2$) of the sampling distribution. A small $\sigma$ collapses the output to the "mean" image, while a larger $\sigma$ (like $\sigma=1.0$, which matches the prior) explores the full generative capability of the model. This demonstrates that the model has successfully learned to map a continuous, centered Gaussian distribution to the space of Fashion-MNIST images.


