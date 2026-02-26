from tqdm import tqdm
import pandas as pd
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hypll.optim import RiemannianAdam

from utils.model import cancer_classifier_hyperbolic
from utils.plot import plot_poincare_embeddings, show_history

def compute_layer_grad_norms(model, p=2): 
	"""
	Compute per-layer gradient norms for a model with Euclidean and hyperbolic parameters. 
	Hyperbolic parameters (ManifoldParameter) use Riemannian gradiens if available. 
	Return a dict: {layer_name: grad_norm}
	"""
	layer_grads = defaultdict(list)

	for name, module in model.named_modules(): 
		if '.' in name and name.startswith('encoder'): 
			name = name.split('.')[1]
		elif '.' in name: 
			name = name.split('.')[0]
		
		for param_name, param in module.named_parameters(recurse=False): 
			if name == '': 
				name = param_name
			# Get Riemannian gradient if available
			grad = getattr(param, "riemannian_grad", param.grad)
			if grad is None: 
				continue

			layer_grads[name].append(grad.detach().view(-1))
		
	layer_norms = {}
	for layer, grads in layer_grads.items(): 
		flat = torch.cat(grads)
		layer_norms[layer] = torch.norm(flat, p=p).item() #p=2 is L2 norm, p=1 is L1 norm
		
	return layer_norms


def Riemannian_optimizer(model, lr_encoder=1e-3, lr_prototypes=1e-2, wd=0.005):
	if not model.hyperbolic:
		return torch.optim.Adam(model.parameters(), lr=lr_encoder, weight_decay=wd)
	
	else: 
		encoder_params = [p for n, p in model.named_parameters() if n != 'prototypes']
		prototype_params = [model.prototypes]
		optimizer = RiemannianAdam([{'params': encoder_params, 'lr': lr_encoder}, {'params': prototype_params, 'lr': lr_prototypes}], lr=lr_encoder)
		return optimizer
	
class Average:
	def __init__(self):
		self.n = 0
		self.val = 0
	
	def add(self, x):
		self.val = (self.val * self.n + x) / (self.n + 1)
		self.n += 1
	
	def item(self):
		return self.val

class EpochLayerNorm: 
	def __init__(self): 
		self.layer_norms = defaultdict(list)
	
	def add(self, layer_norms: dict): 
		for layer, val in layer_norms.items(): 
			self.layer_norms[layer].append(val)

	def item(self): 
		return {layer: sum(vals)/len(vals) for layer, vals in self.layer_norms.items()}

def accuracy(logits, targets):
	return (logits.argmax(dim=1) == targets).float().mean().item()


def fit_model(model: cancer_classifier_hyperbolic, train_loader: DataLoader, val_loader: DataLoader, epochs: int=150, wd: float=0.005, lr_encoder: float=1e-3, lr_prototypes: float=1e-2, step_size: int=50, gamma: float=0.8, pseudo_batch: int=16, lr_decay: bool=True, 
			  plot_embeddings: bool=False, early_stopping: bool=False, patience: int=10, output_dir: str='Steps/training/', cancer_type_labels: list=None, track_gradient = False, model_name=None, save_history=True) -> dict:
	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	print("Using device:", device)
	model.to(device)

	if not model_name:
		model_name = f'{output_dir}/best_model.pth'

	best_val_loss = float('inf')
	early_stopping_counter = 0
	best_epoch = 0

	train_loss_history, train_acc_history, val_loss_history, val_acc_history, layer_norm_history = [], [], [], [], []

	optimizer = Riemannian_optimizer(model, lr_encoder=lr_encoder, lr_prototypes=lr_prototypes, wd=wd)

	if lr_decay:
		lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
	
	if plot_embeddings and model.hyperbolic:
		plot_poincare_embeddings(model, epoch=0, labels=cancer_type_labels, output_path=f'{output_dir}/poincare_epoch_0.png')

	for epoch in range(1, epochs+1):
		model.train()

		train_loss = Average()
		train_accuracy = Average()
		gradients = EpochLayerNorm()

		progress = tqdm(total = len(train_loader)//pseudo_batch, desc = f'Training of {epoch}/{epochs}', unit = 'batch')

		for step, (data, target) in enumerate(train_loader, start=1):
			data, target = data.to(device), target.to(device)

			logits = model(data)
			loss = F.cross_entropy(logits, target)

			train_loss.add(loss.item())
			train_accuracy.add(accuracy(logits, target))

			loss = loss / pseudo_batch
			loss.backward()

			if track_gradient: 
				layer_norms = compute_layer_grad_norms(model)
				gradients.add(layer_norms)

			if step % pseudo_batch == 0:
				optimizer.step()
				optimizer.zero_grad()
				progress.update(1)

		if lr_decay:
			lr_scheduler.step()

		progress.close()

		# Validation Step
		val_loss = Average()
		val_accuracy = Average()

		progress = tqdm(total = len(val_loader), desc = f'Validation of {epoch}/{epochs}', unit = 'batch')
		with torch.no_grad():
			for data, target in val_loader:
				data, target = data.to(device), target.to(device)

				logits = model(data)
				loss = F.cross_entropy(logits, target)

				val_loss.add(loss.item())
				val_accuracy.add(accuracy(logits, target))
				progress.update(1)
		progress.close()

		train_loss_history.append(train_loss.item())
		train_acc_history.append(train_accuracy.item())
		val_loss_history.append(val_loss.item())
		val_acc_history.append(val_accuracy.item())
		layer_norm_history.append(gradients.item())

		print(f'Epoch {epoch}: Train Loss={train_loss.item():.4f}, Train Acc={train_accuracy.item():.4f}, Val Loss={val_loss.item():.4f}, Val Acc={val_accuracy.item():.4f}')

		updated = False

		if val_loss.item() <= best_val_loss:
			best_val_loss = val_loss.item()
			best_epoch = epoch
			torch.save(model.state_dict(), model_name)
			early_stopping_counter = 0
			updated = True

		# Plot embeddings on Poincare Disk
		if plot_embeddings and epoch % 5 == 0:
			show_history(train_loss_history, val_loss_history, title='Loss', best_epoch=best_epoch, save_path=f'{output_dir}/loss_history.png')
			show_history(train_acc_history, val_acc_history, title='Accuracy', best_epoch=best_epoch, save_path=f'{output_dir}/accuracy_history.png')
			if model.hyperbolic:
				plot_poincare_embeddings(model, epoch, labels=cancer_type_labels, output_path=f'{output_dir}/poincare_epoch_{epoch}.png')

		if early_stopping and not updated: 
				early_stopping_counter += 1
				print(f"No improvement in validation loss. Early stopping counter: {early_stopping_counter}/{patience}")
				if early_stopping_counter >= patience:
					print(f'Early stopping triggered at epoch {epoch}. Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}.')
					break
	
	if track_gradient: 
		layer_norm_history = pd.DataFrame(layer_norm_history)
		layer_norm_history.to_csv(f'{output_dir}/gradient_history.csv', index=True)

	
	data = {'train_loss': train_loss_history, 'train_accuracy': train_acc_history, 'val_loss': val_loss_history, 'val_accuracy': val_acc_history}
	if save_history:
		df = pd.DataFrame(data)
		df.to_csv(f'{output_dir}/training_history.csv', index=False)
	return data, layer_norm_history, best_epoch