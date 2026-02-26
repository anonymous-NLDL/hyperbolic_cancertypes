import os, argparse, sys

import pandas as pd

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

from utils.model import cancer_classifier_hyperbolic
from utils.training import fit_model, Average, accuracy
from utils.data import PCAWG_Dataset


tmp_dir = os.environ["TMPDIR"]

def open_data(input_dir, fold):
	train, test, val = [f'{input_dir}/{fold}_{split}.txt' for split in ['train', 'test', 'val']]

	data = []
	
	for file in [train, test, val]:
		with open(file, 'r') as f:
			data.append([line.strip() for line in f.readlines()])

	return tuple(data)  # Returns train, test, val as a tuple of lists

def test_model(model: cancer_classifier_hyperbolic, test_loader: DataLoader, device='cuda'):
	test_loss, test_accuracy = Average(), Average()

	for data, target in test_loader: 
		data, target = data.to(device), target.to(device)

		logits = model(data)
		loss = F.cross_entropy(logits, target)

		test_loss.add(loss.item())
		test_accuracy.add(accuracy(logits, target))
	
	return test_loss.item(), test_accuracy.item()	

def nested_Kfold_CV(input_dir: str, model_basename: str, k_folds: int, parameters: dict, device='cuda'): 
	
	test_lossses, test_accuracies, best_epochs = [], [], []

	for fold in range(1, k_folds+1): 
		print(f'\nFold {fold}/{k_folds}', file = sys.stderr)
		print(f'Fold {fold}/{k_folds}', file = sys.stdout)

		modelname = f"{model_basename}_{fold}.pth"

		train, val, test = open_data(input_dir, fold)

		train_loader = DataLoader(PCAWG_Dataset(f'{tmp_dir}/data/train.h5', sample_ids=train), batch_size=1, shuffle=True)
		val_loader = DataLoader(PCAWG_Dataset(f'{tmp_dir}/data/train.h5', sample_ids=val), batch_size=1, shuffle=False)

		model = cancer_classifier_hyperbolic(
			k = parameters['k'],
			embd_dim = parameters['embd_dim'], 
			euclidean_dim = parameters['euclidean_dim'],
			dropout = parameters['dropout'],
			n_head = parameters['n_head'], 
			n_layer = parameters['n_layer'],
			hyperbolic = parameters['hyperbolic'],
			c = parameters['c'],
			clip_r = parameters['r'], 
			n_classes=26,
			temperature = parameters['temperature'],
			clipping = parameters['clipping'])
		
		_, _, best_epoch = fit_model(model, train_loader, val_loader, epochs=parameters['epochs'], lr_encoder=parameters['lr_encoder'], 
					  lr_prototypes=parameters['lr_prototypes'], step_size=parameters['step_size'], gamma=parameters['gamma'], 
					  pseudo_batch=1, lr_decay=parameters['lr_decay'], early_stopping=True, patience=parameters['patience'], model_name=modelname, save_history=False)
		
		model.load_state_dict(torch.load(modelname, map_location=torch.device(device), weights_only=False))
		test_loss, test_accuracy = test_model(model, DataLoader(PCAWG_Dataset(f'{tmp_dir}/data/train.h5', sample_ids=test), batch_size=1, shuffle=False), device=device)
		
		print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}, Best Epoch: {best_epoch}\n')

		best_epochs.append(best_epoch)
		test_lossses.append(test_loss)
		test_accuracies.append(test_accuracy)
	
	folds = [i for i in range(1, k_folds+1)] + ['average']
	test_lossses.append(sum(test_lossses)/len(test_lossses))
	test_accuracies.append(sum(test_accuracies)/len(test_accuracies))
	best_epochs.append(max(best_epochs))

	df = pd.DataFrame({'fold': folds, 'test_loss': test_lossses, 'test_accuracy': test_accuracies, 'best_epoch': best_epochs})
	print(f'Average Test Loss: {sum(test_lossses)/len(test_lossses):.4f}, Average Test Accuracy: {sum(test_accuracies)/len(test_accuracies):.4f}, Average training epochs: {sum(best_epochs)/len(best_epochs):.2f}')

	return df



def main(): 
	parser = argparse.ArgumentParser(description="Nested Cross-Validation for Hyperbolic Cancer Classifier")

	parser.add_argument('-s', '--subfolder', type=str, required=True, help='Subfolder for saving results')
	parser.add_argument('-n', '--cv_name', type=str, required=True, help='Name for the cross-validation run')
	parser.add_argument('-i', '--input_dir', type=str, required=True, help='Directory containing the input data files')
	parser.add_argument('--k_folds', type=int, default=5, help='Number of folds for cross-validation')
	parser.add_argument('--epochs', type=int, default=200, help='Number of epochs for training each fold')
	parser.add_argument('--patience', type=int, default=10, help='Patience for early stopping')

	# Parameters for model and training 
	parser.add_argument('--k', type=int, default=7, help='k-mer length around mutation')
	parser.add_argument('--embd_dim', type=int, default=512, help='Embedding dimension for the model')
	parser.add_argument('--euclidean_dim', type=int, default=128, help='Dimension of the euclidean space in the model')
	parser.add_argument('--dropout', type=float, default=0.0, help='Dropout rate for the model')
	parser.add_argument('--n_head', type=int, default=4, help='Number of attention heads in the model')
	parser.add_argument('--n_layer', type=int, default=2, help='Number of layers in the model')
	parser.add_argument('--hyperbolic', action='store_true', help='Whether to use hyperbolic geometry in the model')
	parser.add_argument('--c', type=float, default=0.05, help='Curvature for the hyperbolic space')
	parser.add_argument('--r', type=float, default=3.0, help='Clipping radius for the model')
	parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for scaling the logits in the model')
	parser.add_argument('--clipping', action='store_true', help='Whether to apply gradient clipping during training')
	parser.add_argument('--lr_encoder', type=float, default=1e-3, help='Learning rate for the encoder part of the model')
	parser.add_argument('--lr_prototypes', type=float, default=1e-2, help='Learning rate for the prototypes in the model')
	parser.add_argument('--step_size', type=int, default=50, help='Step size for learning rate decay')
	parser.add_argument('--gamma', type=float, default=0.8, help='Gamma for learning rate decay')
	parser.add_argument('--lr_decay', action='store_true', help='Whether to apply learning rate decay during training')

	args = parser.parse_args()

	print(f"Running nested cross-validation with the following parameters:\nCV name={args.cv_name}\n\tk={args.k}, embd_dim={args.embd_dim}, euclidean_dim={args.euclidean_dim}\n\tdropout={args.dropout}, n_head={args.n_head}, n_layer={args.n_layer}\n\thyperbolic={args.hyperbolic}, c={args.c}, r={args.r}, temperature={args.temperature}\n\tclipping={args.clipping}, lr_encoder={args.lr_encoder}, lr_prototypes={args.lr_prototypes}\n\tstep_size={args.step_size}, gamma={args.gamma}, lr_decay={args.lr_decay}\n")

	parameters = {
		'k': args.k,
		'embd_dim': args.embd_dim,
		'euclidean_dim': args.euclidean_dim,
		'dropout': args.dropout,
		'n_head': args.n_head,
		'n_layer': args.n_layer,
		'hyperbolic': args.hyperbolic,
		'c': args.c,
		'r': args.r,
		'temperature': args.temperature,
		'clipping': args.clipping,
		'lr_encoder': args.lr_encoder,
		'lr_prototypes': args.lr_prototypes,
		'step_size': args.step_size,
		'gamma': args.gamma,
		'lr_decay': args.lr_decay,
		'epochs': args.epochs,
		'patience': args.patience
	}

	os.makedirs(f'Steps/{args.subfolder}', exist_ok=True)

	model_basename = f'Steps/{args.subfolder}/{args.cv_name}'
	df = nested_Kfold_CV(input_dir=args.input_dir, model_basename=model_basename, k_folds=args.k_folds, parameters=parameters)
	outputfile = f'Steps/{args.subfolder}/{args.cv_name}_results.csv'
	df.to_csv(outputfile, index=False)

if __name__ == "__main__":
	main()