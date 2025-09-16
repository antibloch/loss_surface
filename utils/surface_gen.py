import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import h5py
from typing import Tuple, List, Optional
import copy


class LossSurfaceGenerator:
    """
    Generate 3D loss surfaces for neural networks by perturbing weights along random directions.
    """
    
    def __init__(self, model: nn.Module, dataloader, criterion: nn.Module, device='cuda'):
        """
        Initialize the loss surface generator.
        
        Args:
            model: PyTorch model to analyze
            dataloader: DataLoader containing the dataset
            criterion: Loss function (e.g., nn.CrossEntropyLoss())
            device: Device to run computations on
        """
        self.model = model.to(device)
        self.dataloader = dataloader
        self.criterion = criterion.to(device)
        self.device = device
        
        # Store original weights
        self.original_weights = self._get_weights()
        
    def _get_weights(self) -> List[torch.Tensor]:
        """Extract model weights as a list of tensors."""
        return [p.data.clone() for p in self.model.parameters()]
    
    def _set_weights(self, weights: List[torch.Tensor]):
        """Set model weights from a list of tensors."""
        for p, w in zip(self.model.parameters(), weights):
            p.data.copy_(w)
    
    def _weights_to_vector(self, weights: List[torch.Tensor]) -> torch.Tensor:
        """Convert list of weight tensors to a single vector."""
        return torch.cat([w.view(-1) for w in weights])
    
    def _vector_to_weights(self, vector: torch.Tensor, weight_shapes: List[torch.Size]) -> List[torch.Tensor]:
        """Convert vector back to list of weight tensors with original shapes."""
        weights = []
        idx = 0
        for shape in weight_shapes:
            size = np.prod(shape)
            weights.append(vector[idx:idx+size].view(shape))
            idx += size
        return weights
    
    def _create_random_direction(self, normalize: bool = True, 
                               ignore_bn: bool = True) -> List[torch.Tensor]:
        """
        Create a random direction with same dimensions as model weights.
        
        Args:
            normalize: Whether to normalize directions at filter level
            ignore_bn: Whether to ignore batch norm parameters
            
        Returns:
            List of direction tensors
        """
        directions = []
        for p in self.model.parameters():
            if ignore_bn and len(p.shape) <= 1:
                # Set bias and BN parameters to zero
                directions.append(torch.zeros_like(p))
            else:
                directions.append(torch.randn_like(p))
        
        # Normalize directions at filter level
        if normalize:
            self._normalize_directions(directions)
            
        return directions
    
    def _normalize_directions(self, directions: List[torch.Tensor]):
        """Normalize directions using filter-wise normalization."""
        for i, (direction, weight) in enumerate(zip(directions, self.original_weights)):
            if direction.dim() > 1:
                # For conv/linear layers, normalize each filter
                if direction.dim() == 4:  # Conv layers
                    for d_filter, w_filter in zip(direction, weight):
                        norm_w = w_filter.norm()
                        norm_d = d_filter.norm()
                        if norm_d > 0:
                            d_filter.mul_(norm_w / (norm_d + 1e-10))
                elif direction.dim() == 2:  # Linear layers
                    norm_w = weight.norm()
                    norm_d = direction.norm()
                    if norm_d > 0:
                        direction.mul_(norm_w / (norm_d + 1e-10))
    
    def _evaluate_loss_and_accuracy(self) -> Tuple[float, float]:
        """
        Evaluate average loss and accuracy on the dataloader.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for inputs, targets in self.dataloader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item() * inputs.size(0)
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total_samples += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        avg_loss = total_loss / total_samples
        accuracy = 100.0 * correct / total_samples
        
        return avg_loss, accuracy
    
    def generate_2d_surface(self, x_range: Tuple[float, float] = (-1.0, 1.0),
                          y_range: Tuple[float, float] = (-1.0, 1.0),
                          resolution: int = 25,
                          directions: Optional[Tuple[List[torch.Tensor], 
                                                   List[torch.Tensor]]] = None) -> dict:
        """
        Generate 2D loss surface by perturbing weights along two directions.
        
        Args:
            x_range: Range for x-axis perturbations (min, max)
            y_range: Range for y-axis perturbations (min, max)  
            resolution: Number of points along each axis
            directions: Optional tuple of (x_direction, y_direction). If None, random directions are used.
            
        Returns:
            Dictionary containing coordinates and loss/accuracy values
        """
        # Create or use provided directions
        if directions is None:
            x_direction = self._create_random_direction()
            y_direction = self._create_random_direction()
        else:
            x_direction, y_direction = directions
        
        # Create coordinate grids
        x_coords = np.linspace(x_range[0], x_range[1], resolution)
        y_coords = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x_coords, y_coords)
        
        # Initialize result arrays
        losses = np.zeros_like(X)
        accuracies = np.zeros_like(X)
        
        print(f"Computing loss surface over {resolution}x{resolution} grid...")
        
        # Compute loss at each point
        for i in range(resolution):
            for j in range(resolution):
                x_step = X[i, j]
                y_step = Y[i, j]
                
                # Perturb weights
                perturbed_weights = []
                for orig_w, x_dir, y_dir in zip(self.original_weights, x_direction, y_direction):
                    perturbed_w = orig_w + x_step * x_dir + y_step * y_dir
                    perturbed_weights.append(perturbed_w)
                
                # Set perturbed weights and evaluate
                self._set_weights(perturbed_weights)
                loss, accuracy = self._evaluate_loss_and_accuracy()
                
                losses[i, j] = loss
                accuracies[i, j] = accuracy
                
                if (i * resolution + j + 1) % 10 == 0:
                    print(f"Progress: {i * resolution + j + 1}/{resolution * resolution}")
        
        # Restore original weights
        self._set_weights(self.original_weights)
        
        return {
            'x_coords': x_coords,
            'y_coords': y_coords,
            'X': X,
            'Y': Y,
            'losses': losses,
            'accuracies': accuracies,
            'x_direction': x_direction,
            'y_direction': y_direction
        }
    
    def save_surface_data(self, surface_data: dict, filename: str):
        """Save surface data to HDF5 file."""
        with h5py.File(filename, 'w') as f:
            f['xcoordinates'] = surface_data['x_coords']
            f['ycoordinates'] = surface_data['y_coords'] 
            f['train_loss'] = surface_data['losses']
            f['train_acc'] = surface_data['accuracies']
    
    def plot_3d_surface(self, surface_data: dict, 
                       loss_max: float = 10.0,
                       save_path: Optional[str] = None,
                       show_plot: bool = True):
        """
        Create 3D surface plot of the loss landscape.
        
        Args:
            surface_data: Dictionary returned by generate_2d_surface()
            loss_max: Maximum loss value to display
            save_path: Path to save the plot (optional)
            show_plot: Whether to display the plot
        """
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        X, Y = surface_data['X'], surface_data['Y']
        Z = surface_data['losses']
        
        # Clip extreme loss values
        Z_clipped = np.clip(Z, 0, loss_max)
        
        # Create surface plot
        surf = ax.plot_surface(X, Y, Z_clipped, cmap='viridis', 
                              linewidth=0, antialiased=True, alpha=0.8)
        
        # Add contour lines at the bottom
        contours = ax.contour(X, Y, Z_clipped, zdir='z', 
                             offset=0, cmap='viridis', alpha=0.5)
        
        ax.set_xlabel('X Direction')
        ax.set_ylabel('Y Direction')
        ax.set_zlabel('Loss')
        ax.set_title('3D Loss Surface Visualization')
        ax.set_zlim(0, loss_max)
        
        # Add colorbar
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        if show_plot:
            plt.show()
    
    def plot_2d_contour(self, surface_data: dict,
                       levels: int = 20,
                       save_path: Optional[str] = None,
                       show_plot: bool = True):
        """
        Create 2D contour plot of the loss landscape.
        
        Args:
            surface_data: Dictionary returned by generate_2d_surface()
            levels: Number of contour levels
            save_path: Path to save the plot (optional)
            show_plot: Whether to display the plot
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        X, Y = surface_data['X'], surface_data['Y']
        Z = surface_data['losses']
        
        # Create filled contour plot
        contour_filled = ax.contourf(X, Y, Z, levels=levels, cmap='viridis')
        contour_lines = ax.contour(X, Y, Z, levels=levels, colors='black', 
                                  linewidths=0.5, alpha=0.7)
        
        ax.set_xlabel('X Direction')
        ax.set_ylabel('Y Direction')
        ax.set_title('2D Loss Surface Contours')
        
        # Add colorbar
        plt.colorbar(contour_filled, ax=ax)
        
        # Add contour labels
        ax.clabel(contour_lines, inline=True, fontsize=8)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Contour plot saved to {save_path}")
        
        if show_plot:
            plt.show()

