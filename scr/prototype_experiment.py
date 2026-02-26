import os

import torch
from torch.utils.data import DataLoader

from utils.model import cancer_classifier_hyperbolic, calculate_hyperbolic_prototypes, get_prototype_labels
from utils.plot import plot_comparison
from utils.training import fit_model
from utils.data import PCAWG_Dataset


def main(): 
	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	print("Using device:", device)
	tmp_dir = os.environ["TMPDIR"]

	outputdir = 'Steps/prototype_experiment'
	os.makedirs(outputdir, exist_ok=True)
	os.makedirs('Figures', exist_ok=True)
	
	results = {}

	inputs = [
		'random', 
		'boundary', 
		'encoder',
		]

	train_data = PCAWG_Dataset(f'{tmp_dir}/data/train.h5')
	
	train_loader = DataLoader(train_data, batch_size=1, shuffle=True)
	val_loader = DataLoader(PCAWG_Dataset(f'{tmp_dir}/data/val.h5'), batch_size=1, shuffle=False)

	cancer_labels = get_prototype_labels(f'{tmp_dir}/data/class_info.csv')

	for prototype_type in inputs: 
		prototype_output = f'{outputdir}/{prototype_type}'
		os.makedirs(prototype_output, exist_ok=True)

		if prototype_type == 'encoder': 
			print(f'Calculating prototypes from pre-trained model')
			pretrained_model = cancer_classifier_hyperbolic(k=7, dropout=0.1, n_head=4, n_layer=1, hyperbolic=False, n_classes=len(cancer_labels), embd_dim=512)
			pretrained_model.load_state_dict(torch.load('Steps/euclidean_model/best_model.pth', map_location=torch.device(device), weights_only=True))
			pretrained_model.encoder.to(device)

			prototypes = calculate_hyperbolic_prototypes(pretrained_model, c=0.05, data=train_data, n_classes=len(cancer_labels), device=device)


		model = cancer_classifier_hyperbolic(k=7, embd_dim=512, dropout=0.1, n_head=4, clipping=True, n_classes=len(cancer_labels), hyperbolic=True, prototype_type=prototypes if prototype_type == 'encoder' else prototype_type) 
		if prototype_type == 'encoder':
			model.encoder.load_state_dict(pretrained_model.encoder.state_dict())
		
		test_result, _, _ = fit_model(model, train_loader, val_loader, epochs=150, lr_encoder=1e-3, lr_prototypes=1e-2, step_size=50, gamma=0.8, pseudo_batch=1, lr_decay=True, plot_embeddings=True, early_stopping=False, output_dir=prototype_output, cancer_type_labels=cancer_labels)
		results[prototype_type] = test_result
	
	plot_comparison(results, outputfile='Figures/prototype_comparison_loss.png', metric='loss', title='Training and Validation Loss Comparison for Different Prototype Initializations')
	plot_comparison(results, outputfile='Figures/prototype_comparison_accuracy.png', metric='accuracy', title='Training and Validation Accuracy Comparison for Different Prototype Initializations')

if __name__ == "__main__":
	main()