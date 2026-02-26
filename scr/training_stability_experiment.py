import os 

import torch
from torch.utils.data import DataLoader

from utils.model import cancer_classifier_hyperbolic, get_prototype_labels
from utils.plot import plot_comparison, plot_gradients_epochs, plot_gradient_layer 
from utils.training import fit_model
from utils.data import PCAWG_Dataset

def main(): 
	tmp_dir = os.environ["TMPDIR"]

	outputdir = 'Steps/training_experiment'
	os.makedirs(outputdir, exist_ok=True)
	os.makedirs('Figures/training_comparison', exist_ok=True)

	results = {}
	gradients = {}

	inputs = [
		('Baseline', False, [1e-3, 1e-3], False, 0.0),
		('Dropout', False, [1e-3, 1e-3], False, 0.3),
		('Lr_decay', False, [1e-3, 1e-3], True, 0.0),
		('Dropout+lr_decay', False, [1e-3, 1e-3], True, 0.3),
		('Dif_lr', False, [1e-3, 1e-2], False, 0.0),
		('Dif_lr+dropout', False, [1e-3, 1e-2], False, 0.3),
		('Dif_lr+lr_decay', False, [1e-3, 1e-2], True, 0.0),
		('Dif_lr+lr_decay+dropout', False, [1e-3, 1e-2], True, 0.3),
		('Clipping', True, [1e-3, 1e-3], False, 0.0),
		('Clipping+dropout', True, [1e-3, 1e-3], False, 0.3),
		('Clipping+lr_decay', True, [1e-3, 1e-3], True, 0.0),
		('Clipping+lr_decay+dropout', True, [1e-3, 1e-3], True, 0.3),
		('Clipping+dif_lr', True, [1e-3, 1e-2], False, 0.0),
		('Clipping+dif_lr+dropout', True, [1e-3, 1e-2], False, 0.3),
		('Clipping+dif_lr+lr_decay', True, [1e-3, 1e-2], True, 0.0),
		('Clipping+dif_lr+lr_decay+dropout', True, [1e-3, 1e-2], True, 0.3),
	]

	train_loader = DataLoader(PCAWG_Dataset(f'{tmp_dir}/data/train.h5'), batch_size=1, shuffle=True)
	val_loader = DataLoader(PCAWG_Dataset(f'{tmp_dir}/data/val.h5'), batch_size=1, shuffle=False)

	for name, clipping, lrs, lr_decay, dropout in inputs: 
		training_output = f'{outputdir}/{name}'
		os.makedirs(training_output, exist_ok=True)

		model = cancer_classifier_hyperbolic(k=7, embd_dim=512, dropout=dropout, n_head=4, hyperbolic=True, clipping=clipping)
		result, gradient, _ = fit_model(model, train_loader, val_loader, epochs=200, lr_encoder=lrs[0], lr_prototypes=lrs[1], lr_decay=lr_decay, output_dir=training_output, track_gradient=True) # Change back to 200

		results[name] = result
		gradients[name] = gradient
	
	plot_comparison(results, outputfile='Figures/training_comparison_loss.png', metric='loss', title='Training and Validation Loss Comparison for Different Training Strategies')
	plot_comparison(results, outputfile='Figures/training_comparison_accuracy.png', metric='accuracy', title='Training and Validation Accuracy Comparison for Different Training Strategies')
	
	for name, gradient in gradients.items(): 
		plot_gradients_epochs(gradient, outputfile=f'Figures/training_comparison/{name}_gradient.png', title='Gradient Norms Across Epochs for Different Training Strategies')
	plot_gradient_layer(gradients, outputfile='Figures/training_comparison_gradient_layer.png', title='Gradient Norms Across Layers for Different Training Strategies')


if __name__ == '__main__': 
	main()