import argparse, os, h5py

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from sklearn.model_selection import StratifiedKFold, train_test_split

from collections import defaultdict


def get_cancer_types(metadata: str, IDs: list, sampleID_columns: str = 'sample', cancertype_column: str = 'histology_abbreviation') -> list: 
	metadata = pd.read_csv(metadata, sep='\t')
	cancer_types = [metadata[metadata[sampleID_columns] == id][cancertype_column].iloc[0] for id in IDs]
	return cancer_types

def group_by_sample(data: h5py.File) -> dict: 
	samples_to_files = defaultdict(list)

	for sample in data.keys(): 
		sample_ID = data[sample]['ID'][()].decode('utf-8')  # Assuming the ID is stored as bytes, decode it to a string
		samples_to_files[sample_ID].append(sample)
	
	return samples_to_files

def sample_to_file_indices(data: h5py.File, fold_assignments: dict) -> dict:
	"""
	Returns a dictionary mapping fold numbers to lists of indices for the samples in the data.
	"""
	samples = list(data.keys()) 
	
	fold_indices = {}
	
	for fold, ids in fold_assignments.items():
		indices = np.array([np.nan] * len(samples))

		for i, sample in enumerate(samples): 
			sample_ID = data[sample]['ID'][()].decode('utf-8')  # Assuming the ID is stored as bytes, decode it to a string
			indices[i] = ids.get(sample_ID, np.nan)
		
		fold_indices[fold] = indices
		
	return fold_indices

def sampe_indices(data: h5py.File) -> list: 
	"""
	Returns a list of indices for the samples in the files.
	"""
	sample_ids = []
	samples = list(data.keys())
	for sample in samples: 
		sample_ID = data[sample]['ID'][()].decode('utf-8')  # Assuming the ID is stored as bytes, decode it to a string
		sample_ids.append(sample_ID)
	sample_indices = list(set(sample_ids))
	
	indices = [sample_indices.index(sample_id) for sample_id in sample_ids]

	return indices

def cancer_types_to_indices(cancer_types: list, data: h5py.File) -> list:
	"""
	Returns a list of indices for the cancer types in the files.
	"""
	cancer_type_list = []

	samples = list(data.keys())

	for sample in samples: 
		sample_ID = data[sample]['ID'][()].decode('utf-8')  # Assuming the ID is stored as bytes, decode it to a string
		cancer_type_list.append(cancer_types[sample_ID])
	cancer_type_indices = list(set(cancer_type_list))
	
	indices = [cancer_type_indices.index(ct) for ct in cancer_type_list]

	return indices

def plot_cv(files, fold_assignments: dict, cancer_types: dict, output_dir: str):
	
	cmap_data = plt.cm.Paired
	cmap_cv = plt.cm.coolwarm

	lw = 25

	fold_indices = sample_to_file_indices(files, fold_assignments)
	ids = sampe_indices(files)
	cancer_types = cancer_types_to_indices(cancer_types, files)

	fig, ax = plt.subplots(figsize=(28, 5)) 

	for fold, indices in fold_indices.items():
		ax.scatter(range(len(indices)), 
			 [fold - 0.5] * len(indices),
			 c=indices,
			 marker='_',
			 lw = lw, 
			 cmap=cmap_cv,
			 vmin = -0.2,
			 vmax = 1.2)
	
	ax.scatter(range(len(files)),
			[fold + 0.5] * len(files),
			c=ids,
			marker="_", 
			lw=lw,
			cmap=cmap_data)
	
	ax.scatter(range(len(files)),
			[fold + 1.5] * len(files),
			c=cancer_types,
			marker='_',
			lw=lw,
			cmap=cmap_data)
	
	yticklabels = list(range(1, len(fold_indices)+1)) + ['sample', 'cancer types']

	ax.set(
		yticks=np.arange(len(fold_indices) + 2) + 0.5,
		yticklabels=yticklabels,
		xlabel='Sample Index',
		ylabel='CV iteration',
		ylim = [len(fold_indices) + 2.2, -0.2],
		xlim = [0, len(files)],
	)
	
	ax.legend(
		[Patch(color=cmap_cv(0.8)), 
		 Patch(color=cmap_cv(0.02))],
		['Train', 'Validation'],
		loc = (1.02, 0.8)
	)
	fig.subplots_adjust(right=0.7)
	plt.savefig(os.path.join(output_dir, 'cv_plot.png'), bbox_inches='tight', dpi=300)
	plt.close(fig)

def make_splits(data: h5py.File, metadata: str, output_dir: str, folds: int = 5, inner_val_size = 0.1, sampleID_columns: str = 'sample', cancertype_column: str = 'histology_abbreviation') -> list: 
	"""
	Splits the data into k folds for cross-validation. 
	For each fold a train, validation, and test set is created.
	The validation set it used for early stopping during training, while the test set is used for final evaluation.

	Uses stratified sampling to ensure that the distribution of cancer types is preserved across the folds and that all splits from one sample is peserved in the same fold.

	Parameters:
	- data (list): The data to be split.
	- folds (int): The number of folds to split the data into.

	Returns:
	- list: A list of dictionaries, each containing 'train', 'val', and 'test' splits.
	"""
	samples_to_files = group_by_sample(data)
	sample_ids = list(samples_to_files.keys())
	cancer_types = get_cancer_types(metadata, sample_ids, sampleID_columns=sampleID_columns, cancertype_column=cancertype_column)
	
	kf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

	sample_assignments = {} # Collect assignment info for plotting

	for fold, (train_index, test_index) in enumerate(kf.split(sample_ids, cancer_types), start=1):
		train_ids, train_labels = [sample_ids[i] for i in train_index], [cancer_types[i] for i in train_index]
		inner_train_ids, inner_val_ids, _, _ = train_test_split(train_ids, train_labels, test_size=inner_val_size, stratify=train_labels, random_state=42)

		test_ids = [sample_ids[i] for i in test_index]

		sample_assignments[fold] = {id: split for split, ids in enumerate([inner_train_ids+inner_val_ids, test_ids]) for id in ids}
		
		with open(os.path.join(output_dir, f'{fold}_train.txt'), 'w') as f:
			f.write('\n'.join([f for id in inner_train_ids for f in samples_to_files[id]]))
		with open(os.path.join(output_dir, f'{fold}_val.txt'), 'w') as f:
			f.write('\n'.join([f for id in inner_val_ids for f in samples_to_files[id]]))
		with open(os.path.join(output_dir, f'{fold}_test.txt'), 'w') as f:
			f.write('\n'.join([f for id in test_ids for f in samples_to_files[id]]))
	
	return sample_assignments, {sample_ids[i]: cancer_types[i] for i in range(len(sample_ids))}

def main(): 
	parser = argparse.ArgumentParser(description='Nested Cross-Validation for Cancer Classifier')
	parser.add_argument('--output_dir', type=str, required=True, help='Output directory for files of splits')
	parser.add_argument('--metadata', type=str, required=True, help='Path to the metadata file')
	parser.add_argument('--data', type=str, required=True, help='Path to the dataset HDF5 file')
	parser.add_argument('--sampleID_columns', type=str, default='sample', help='Column name for sample IDs in the metadata file')
	parser.add_argument('--cancertype_column', type=str, default='histology_abbreviation', help='Column name for cancer types in the metadata file')
	parser.add_argument('--k_folds', type=int, default=5, help='Number of outer folds for cross-validation')
	parser.add_argument('--inner_val_size', type=float, default=0.2, help='Proportion of the training set to use for validation in inner folds')
	

	args = parser.parse_args()

	h5 = h5py.File(args.data, 'r')

	os.makedirs(args.output_dir, exist_ok=True)

	sample_assignments, cancer_types = make_splits(h5, args.metadata, args.output_dir, folds=args.k_folds, inner_val_size=args.inner_val_size, sampleID_columns=args.sampleID_columns, cancertype_column=args.cancertype_column)
	plot_cv(h5, sample_assignments, cancer_types, args.output_dir)

	h5.close()

if __name__ == '__main__':
	main()

