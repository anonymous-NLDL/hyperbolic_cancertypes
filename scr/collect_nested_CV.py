import sys, os, re

import pandas as pd 
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.colors as colors
import colorcet as cc

def plot_cv_results(results: dict, outputfile: str): 
	means = [np.mean(r[:-1]) for r in results.values()]
	stds = [np.std(r[:-1]) for r in results.values()]

	labels = list(results.keys())

	fig, ax = plt.subplots(figsize=(12, 10))
	ax.bar(range(len(results)), means, yerr=stds, capsize=5, color='cornflowerblue', edgecolor='black')

	ax.set_xticks(range(len(results)))
	ax.set_xticklabels(labels, rotation=45, ha='right', fontsize = 8)
	ax.set_ylabel('Mean CV Score', fontweight='bold')

	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)

	plt.savefig(outputfile, dpi=300, bbox_inches='tight')
	plt.close()

def plot_cv_results2(data, params: list, outputfile: str, jitter_strength=0.01, metric='accuracy'):
	data = np.asarray(data)
	n_params = data.shape[1]

	rng = np.random.default_rng(seed=42)

	fig, axes = plt.subplots(1, n_params-1, figsize=(5*n_params, 5), sharey=False)

	data_min = data.min(axis=0)
	data_max = data.max(axis=0)
	data_norm = (data - data_min) / (data_max - data_min + 1e-8)


	metric_norm = data_norm[:, -1]

	norm = colors.Normalize(vmin=metric_norm.min(), vmax=metric_norm.max())
	cmap = cc.cm.CET_L4

	x = np.arange(n_params+1)

	for i, ax in enumerate(axes): 
		ax.tick_params(axis='both', which='both', length=0)
		ax.set_xlim(i, i+1)
		ax.set_xticks([i, i+1])
		ax.set_xticklabels([params[i], params[i+1]], fontsize=12, fontweight='bold')
		ax.set_yticks([0, 1])
		ax.set_yticklabels([data_min[i], data_max[i]], fontweight='bold')
		ax.spines['top'].set_visible(False)
	
	ax_acc = axes[-1].twinx()
	ax_acc.set_yticks(np.linspace(0, 1, 5))
	ax_acc.set_yticklabels([f'{n:.2f}' for n in np.linspace(data_min[-1], data_max[-1], 5)], fontweight='bold')
	ax_acc.spines['top'].set_visible(False)

	for run in data_norm: 
		colour = cmap(norm(run[-1]))
		jitter = rng.normal(0, jitter_strength, size=n_params)
		for i in range(n_params-1): 
			axes[i].plot([x[i], x[i+1]], [run[i] + jitter[i], run[i+1] + jitter[i+1]], color=colour, marker = '')

	sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
	sm.set_array([])
	cbar = plt.colorbar(sm, ax=ax_acc, orientation='vertical', pad=0.2)
	cbar.set_label(f'Mean {metric}', fontweight='bold')
	cbar.set_ticks([0, 0.5, 1])
	cbar.set_ticklabels([f'{n:.2f}' for n in np.linspace(data_min[-1], data_max[-1], 3)], fontweight='bold')

	plt.subplots_adjust(wspace=0)

	plt.savefig(outputfile, dpi=300, bbox_inches='tight')
	plt.close()

def make_long(df: pd.DataFrame) -> pd.DataFrame:
	df['fold'] = df.index
	df_long = df.melt(id_vars=["fold"], var_name="config", value_name="score")
	param_dicts = df_long["config"].apply(lambda x: dict(re.findall(r"(\w+)=([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", x)))
	hyperparams = pd.DataFrame(param_dicts.tolist())
	hyperparams = hyperparams.apply(pd.to_numeric)
	df_long = pd.concat([df_long, hyperparams], axis=1)

	return df_long


def main():
	output = sys.argv[1]
	files = sys.argv[2:] 

	csv_dir = 'Results'
	figure_dir = 'Figures'

	os.makedirs(csv_dir, exist_ok=True)
	os.makedirs(figure_dir, exist_ok=True)

	print(f"Given a total of {len(files)} files")

	results_loss = {}
	results_accuracy = {}

	# Format of file names: pooling_channels_relu-slope_lr_wd
	# Files are csv files with columns: fold, test_loss, test_F1, best_epoch

	for file in files: 
		df = pd.read_csv(file, index_col=0)
		name = ', '.join(os.path.basename(file).replace('_results.csv', '').split('_'))
		results_loss[name] = df['test_loss'].tolist() 
		results_accuracy[name] = df['test_accuracy'].tolist()

	loss = pd.DataFrame(results_loss, index=df.index)
	loss.to_csv(f'{csv_dir}/{output}_loss.csv', index=True)
	accuracy = pd.DataFrame(results_accuracy, index=df.index)
	accuracy.to_csv(f'{csv_dir}/{output}_accuracy.csv', index=True)

	loss_data = [[float(hypp.split('=')[1]) for hypp in name.split(', ')] + [results_loss[name][-1]] for name in results_loss]
	loss_params = [hypp.split('=')[0] for hypp in loss.columns.to_list()[1].split(', ')] + ['loss']
	plot_cv_results(results_loss, f'{figure_dir}/{output}_loss.png')
	plot_cv_results2(loss_data, loss_params, f'{figure_dir}/{output}_loss2.png', metric='loss')
	loss_long = make_long(loss)
	print("\n\nEFFECTS ON LOSS:")
	for h in loss_params[:-1]: 
		print(f'\nEffect of {h}:')
		print(loss_long.groupby(h).score.agg(['mean', 'std', 'min', 'max']))

	accuracy_data = [[float(hypp.split('=')[1]) for hypp in name.split(', ')] + [results_accuracy[name][-1]] for name in results_accuracy]
	accuracy_params = [hypp.split('=')[0] for hypp in accuracy.columns.to_list()[1].split(', ')] + ['accuracy']
	plot_cv_results(results_accuracy, f'{figure_dir}/{output}_accuracy.png')
	plot_cv_results2(accuracy_data, accuracy_params, f'{figure_dir}/{output}_accuracy2.png', metric='accuracy')
	accuracy_long = make_long(accuracy)
	print("\n\nEFFECTS ON ACCURACY:")
	for h in accuracy_params[:-1]: 
		print(f'\nEffect of {h}:')
		print(accuracy_long.groupby(h).score.agg(['mean', 'std', 'min', 'max']))

if __name__ == '__main__': 
	main()