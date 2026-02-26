import argparse, sys, os, math

import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

import torch
from torch.utils.data import DataLoader

from hypll.tensors import TangentTensor

from utils.model import cancer_classifier_hyperbolic, get_prototype_labels
from utils.data import PCAWG_Dataset
from utils.plot import heatmap, plot_ROC_PR_curve, cancertype_colormap

def evaluate(df: pd.DataFrame): 
	"""
	"""
	y_true = np.array(df['true_class'])
	y_pred = np.array(df['predicted_class'])

	accuracy = accuracy_score(y_true, y_pred)
	balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
	precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)

	return {'accuracy': accuracy, 'balanced_accuracy': balanced_accuracy, 'precision': precision, 'recall': recall, 'f1': f1}

def class_metrics(df: pd.DataFrame, target_class: int):
	y_true = np.array(df['true_class'])
	y_pred = np.array(df['predicted_class'])

	true_binary = (y_true == target_class)
	pred_binary = (y_pred == target_class)

	TP = np.sum(true_binary & pred_binary)
	FP = np.sum(~true_binary & pred_binary)
	TN = np.sum(~true_binary & ~pred_binary)
	FN = np.sum(true_binary & ~pred_binary)
	
	precision = TP / (TP + FP) if (TP + FP) > 0 else 0
	recall = TP / (TP + FN) if (TP + FN) > 0 else 0
	f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
	accuracy = (TP + TN) / len(df)

	return {'n_samples': TP+FN, 'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}

def plot_poincare_embeddings(data, outputfile, curvature = 0.5): 
	prototypes = data[data.index.str.contains('prototype')]
	samples = data[data.index.str.contains('sample')]

	# 1. Set up plot 
	fig, ax = plt.subplots(figsize=(14, 10))
	ax.set_aspect('equal')

	# 2. Background circle (Poincaré disk)
	radius = 1 / math.sqrt(curvature)
	radius = max(abs(data['dim1'].max()), abs(data['dim1'].min()), abs(data['dim2'].max()), abs(data['dim2'].min())) * 1.1
	ax.add_patch(plt.Circle((0, 0), radius, fill=True, edgecolor='black', facecolor='#f8f9f9', linestyle='-.', linewidth=1, zorder=0))

	# 3. Plot prototypes
	for _, row in prototypes.iterrows():
		ax.scatter(row['dim1'], row['dim2'], color=cancertype_colormap[row['cancer_type']],  s=60, edgecolor='black', zorder=3)
	
	# 4. Plot samples
	for _, row in samples.iterrows():
		ax.scatter(row['dim1'], row['dim2'], marker='*', color=cancertype_colormap[row['cancer_type']], s=30, alpha=0.8, edgecolor='black', linewidth=0.5, zorder=2)

	# 5. Formatting 
	handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cancertype_colormap[ctype], markeredgecolor='black', markersize=10, label=ctype) for ctype in prototypes['cancer_type']]
	ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)

	ax.set_xlim(-radius*1.05, radius*1.05)
	ax.set_ylim(-radius*1.05, radius*1.05)
	ax.axis('off')

	plt.savefig(outputfile, dpi=300, bbox_inches='tight')
	plt.close()

def main(): 
	parser = argparse.ArgumentParser(description='Evaluate a trained model on the test set.')
	parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model.')
	parser.add_argument('--data_path', type=str, required=True, help='Path to the directory containing test data.')
	parser.add_argument('--model_name', type=str, default='model', help='Name for the output files.')
	parser.add_argument('--k', type=int, default=7, help='Size of mutation k-mer.')
	parser.add_argument('--embd_dim', type=int, default=512, help='Dimension of the embedding space.')
	parser.add_argument('--euclidean_dim', type=int, default=128, help='Dimension of the euclidean space in the model.')
	parser.add_argument('--n_head', type=int, default=4, help='Number of attention heads in the model.')
	parser.add_argument('--n_layer', type=int, default=1, help='Number of transformer layers in the model.')
	parser.add_argument('--hyperbolic', action='store_true', help='Whether to use hyperbolic space in the model.')
	parser.add_argument('--c', type=float, default=0.05, help='Curvature for hyperbolic space.')
	parser.add_argument('--n_classes', type=int, default=26, help='Number of classes in the dataset.')
	parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for scaling distances in the model.')
	parser.add_argument('--clipping', action='store_true', help='Whether to apply clipping to the model outputs.')
	parser.add_argument('--r', type=float, default=3.0, help='Clipping radius clipping of Euclidean space.')
	parser.add_argument('--max_length', type=int, default=200000, help='Maximum number of mutations to consider per sample.')
	args = parser.parse_args()

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	
	print("LOADING MODEL AND DATA...")
	
	model = cancer_classifier_hyperbolic(k = args.k, embd_dim = args.embd_dim, euclidean_dim = args.euclidean_dim, dropout = 0.0, n_head = args.n_head, n_layer = args.n_layer, 
									  hyperbolic = args.hyperbolic, c = args.c, n_classes=args.n_classes, temperature=args.temperature, clipping=args.clipping, clip_r=args.r)
	model.load_state_dict(torch.load(args.model_path, map_location=torch.device(device), weights_only=False))

	test_dataset = PCAWG_Dataset(f'{args.data_path}/test.h5', return_labels=True, max_length=args.max_length)
	test_files = DataLoader(test_dataset, batch_size=1, shuffle=False)

	cancer_types = get_prototype_labels(f'{args.data_path}/class_info.csv')

	sample_prototypes = []

	samples = []

	progress = tqdm(total=len(test_files), desc='Predicting on test set', unit='sample')
	for data, target, sample_ID in test_files:

		data, target = data.to(device), target.to(device)
		with torch.no_grad():
			output, x = model(data, plot_prototypes=True)
			prediction = output.argmax(dim=1)
			logits = torch.nn.functional.softmax(output, dim=1).detach().cpu().numpy().flatten()
		
		result = {'ID': sample_ID[0], 'true_class': target.item(), 'true_type': cancer_types[target.item()], 'predicted_class': prediction.item(), 'predicted_type': cancer_types[prediction.item()], 'n_mutations': data.size(1)}
		result.update({f'logit_{i}': logits[i] for i in range(len(logits))})
		samples.append(result)
		sample_prototypes.append((cancer_types[target.item()], x.tensor.detach().cpu().numpy().squeeze()))
		progress.update(1)
	progress.close()

	if args.hyperbolic:
		prototypes = model.manifold.expmap(TangentTensor(data=model.prototypes.tensor, man_dim=1, manifold=model.manifold)).tensor.detach().cpu().numpy()
		prototype_dict = {f'sample_{i}': {'cancer_type': sample_prototypes[i][0], 'dim1': sample_prototypes[i][1][0].item(), 'dim2': sample_prototypes[i][1][1].item()} for i in range(len(sample_prototypes))}
		prototype_dict.update({f'prototype_{i}': {'cancer_type': cancer_types[i], 'dim1': prototypes[i][0].item(), 'dim2': prototypes[i][1].item()} for i in range(prototypes.shape[0])})
		prototype_df = pd.DataFrame.from_dict(prototype_dict, orient='index')

		plot_poincare_embeddings(prototype_df, outputfile=f'Figures/{args.model_name}_poincare_embeddings.png')

	df = pd.DataFrame(samples)
	df.to_csv(f'Results/{args.model_name}_test_predictions.csv', index=False)

	results = evaluate(df)
	with open(f'Results/{args.model_name}_test_metrics.txt', 'w') as f:
		f.write(f"Evaluation results for model {args.model_name}:\n")
		f.write(f"Number of test samples: {len(df)}\n")
		f.write(f"Number of samples subsampled due to length >{args.max_length}: {test_dataset.subsampled}\n")
		for metric, value in results.items():
			f.write(f'{metric}: {value:.6f}\n')

	pr_class_metrics = {}
	for i, cancer_type in enumerate(cancer_types):
		pr_class_metrics[cancer_type] = class_metrics(df, target_class=i)
	pr_class_metrics_df = pd.DataFrame.from_dict(pr_class_metrics, orient='index')
	pr_class_metrics_df.to_csv(f'Results/{args.model_name}_per_class_metrics.csv', index=True) 

	heatmap(df['true_type'].tolist(), df['predicted_type'].tolist(), outputfile=f'Figures/{args.model_name}_heatmap.png')
	n_classes = len(cancer_types)
	plot_ROC_PR_curve(df, cancer_types, method='ROC', outputfile=f'Figures/{args.model_name}_ROC_curve.png', n_classes=n_classes)
	plot_ROC_PR_curve(df, cancer_types, method='PR', outputfile=f'Figures/{args.model_name}_PR_curve.png', n_classes=n_classes)
	plot_ROC_PR_curve(df, ['Micro-Average'], method='ROC', outputfile=f'Figures/{args.model_name}_ROC_curve_average.png', n_classes=n_classes)
	plot_ROC_PR_curve(df, ['Micro-Average'], method='PR', outputfile=f'Figures/{args.model_name}_PR_curve_average.png', n_classes=n_classes)

if __name__ == "__main__":
	main()

