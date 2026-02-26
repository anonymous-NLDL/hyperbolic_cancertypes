import torch, math

if not torch.cuda.is_available():
    from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
    import seaborn as sns

from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib as mpl
import colorcet as cc


cancertype_colormap = {
					   'Biliary-AdenoCA': '#00cd66', 
					   'Bladder-TCC': '#eead0e', 
					   'Bone-Benign': '#ddcdcd',
					   'Bone-Cart': '#ddcdcd', 
					   'Bone-Epith': '#adac44', 
					   'Bone-Leiomyo': '#ffec8b', 
					   'Bone-Osteosarc': '#ffd700', 
					   'Breast-AdenoCA': '#cd6090',
					   'Breast-DCIS': '#ddcdcd',  
					   'Breast-LobularCA': '#ddcdcd', 
					   'Cervix-AdenoCA': '#ddcdcd', 
					   'Cervix-SCC': '#79cdcd', 
					   'CNS-GBM': '#3d3d3d', 
					   'CNS-Medullo': '#d8bfd8', 
					   'CNS-Oligo': '#787878', 
					   'CNS-PiloAstro': '#b0b0b0', 
					   'ColoRect-AdenoCA': '#191970', 
					   'Eso-AdenoCA': '#1e90ff', 
					   'Eso-SCC': '#ff00ff',
					   'Head-SCC': '#8b2323',
					   'Kidney-ChRCC': '#b32f0b', 
					   'Kidney-RCC': '#ff4500', 
					   'Liver-HCC': '#006400', 
					   'Lung-AdenoCA': '#ffffff', 
					   'Lung-SCC': '#fdf5e6', 
					   'Lymph-BNHL': '#698b22', 
					   'Lymph-NOS': '#ddcdcd', 
					   'Lymph-CLL': '#ff7f10', 
					   'Myeloid-AML': '#cd6600', 
					   'Myeloid-MDS': '#ddcdcd',
					   'Myeloid-MPN': '#ffc100', 
					   'Ovary-AdenoCA': '#008b8b', 
					   'Panc-AdenoCA': '#7a378b', 
					   'Panc-Endocrine': '#e066ff', 
					   'Prost-AdenoCA': '#87cefa', 
					   'Skin-Melanoma': '#000000', 
					   'SoftTissue-Leiomyo': '#ddcdcd',
					   'SoftTissue-Liposarc': '#ddcdcd',
					   'Stomach-AdenoCA': '#bfefff', 
					   'Thy-AdenoCA': '#9370db', 
					   'Uterus-AdenoCA': '#ff8c69', 
                       'Micro-Average': 'tab:red',
					   }

def plot_poincare_embeddings(model, epoch, labels=None, output_path=None):
    """
    Visualizes the current state of embeddings on the Poincaré Disk
    with the epoch number rendered inside the plot.
    """
    # 1. Prepare data
    #proto_tangent = TangentTensor(data=model.prototypes.tensor, man_dim=-1, manifold=model.manifold)
    #proto_poincare = model.manifold.expmap(proto_tangent).tensor.detach().cpu().numpy()

    proto_poincare = model.prototypes.tensor.detach().cpu().numpy()

    # 2. Setup Plot
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_aspect('equal')

    # 3. Background Circle (Poincaré Disk Boundary)
    ax.add_patch(plt.Circle((0, 0), 1, fill=True, ec='black', fc='#f8f9f9',
                            linestyle='-.', linewidth=1, zorder=0))
    
    colors = [cancertype_colormap[label] for label in labels] if labels is not None else ['#1f77b4'] * len(proto_poincare)

    # 4. Draw All Nodes
    for i, (x, y) in enumerate(proto_poincare[:, :2]):
        ax.scatter(x, y, color=colors[i], edgecolor='black', s=60, zorder=3)
	
    # 4. Add Epoch Text inside the plot and add legend
    # Placed at top-left (-0.95, 0.9)
    ax.text(-0.95, 0.9, f"Epoch: {epoch}", fontsize=20, fontweight='bold',
            color='black', alpha=0.6, verticalalignment='top')
	
    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[i], markersize=10, label=name, markeredgecolor='black', markeredgewidth=1, ) for i, name in enumerate(labels)]
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)


    # 5. Formatting
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.axis('off')
    if output_path:
        plt.savefig(output_path, dpi=300) 
    plt.close()


def show_history(train_history: list, val_history: list, title: str, smooth_val_history: list = None,  best_epoch: int = None, save_path = None) -> None:
    """
    Plots the training and validation history.
    """
    assert len(train_history) == len(val_history), 'Training and validation history must have the same length.'

    x = list(range(1, len(train_history)+1))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, train_history, label='Training', zorder = 2)
    ax.plot(x, val_history, label='Validation', zorder = 2)
    if smooth_val_history:
        ax.plot(x, smooth_val_history, label='Smoothed Validation', zorder = 2)
    if best_epoch:
        ax.axvline(best_epoch, color='red', linestyle='--', zorder = 3, linewidth = 0.5)

    ax.set_xlabel('Epoch')
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis='y', linestyle='--', zorder = 0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi = 300)
    
    else:
        plt.tight_layout()
        plt.show()
    
    plt.close()

def plot_comparison(results, outputfile, metric = 'loss', title = None):     
    if metric not in ['loss', 'accuracy', 'balanced_accuracy']:
        raise ValueError('Type must be either loss, accuracy or balanced_accuracy')
    
    colors = mpl.colormaps['cet_glasbey_dark'].colors
    
    fig, ax = plt.subplots(figsize=(10, 6))

    handles = []

    for i, (name, result) in enumerate(results.items()):
        name = name.replace('_', ' ')
        x = list(range(1, len(result[f'train_{metric}'])+1))
        
        ax.plot(x, result[f'train_{metric}'], color = colors[i], linestyle = '-', marker='o', linewidth = 0.8, markersize = 3)
        ax.plot(x, result[f'val_{metric}'], color = colors[i], linestyle = '--', marker='x', linewidth = 0.8, markersize = 3)

        handles.append(Line2D([0], [0], color = colors[i], lw=0.5, linestyle='-', marker='o', markersize=3, label = f'{name} (train)'))
        handles.append(Line2D([0], [0], color = colors[i], lw=0.5, linestyle='--', marker='x', markersize=3, label = f'{name} (val)'))
    
    ax.set_xlabel('Epochs', fontweight='bold')
    ax.set_ylabel(f'{metric.replace('_', ' ').capitalize()}', fontweight='bold')

    if title: 
        ax.set_title(title, fontweight='bold')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.grid(axis='y', linestyle='--', alpha=0.6, zorder = 0)

    ax.legend(handles=handles, loc='center left', fontsize=8, frameon=False, bbox_to_anchor=(1.05, 0.5))
    plt.subplots_adjust(right=0.85)  # Adjust the right margin to make space for the legend
    plt.savefig(outputfile, bbox_inches='tight', dpi=300)
    plt.close()

def plot_gradients_epochs(gradients, outputfile, title = None):
    """
    Input is a Pandas DataFrame with columns corresponding to layers and rows corresponding to epochs. Each cell contains the gradient norm for that layer at that epoch.
    """
    colors = mpl.colormaps['cet_glasbey_dark'].colors

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (name, gradient_history) in enumerate(gradients.items()):
        name = name.replace('_', ' ')
        x = list(range(1, len(gradient_history)+1))
        ax.plot(x, gradient_history, color = colors[i], linestyle = '-', marker='', linewidth = 2, markersize = 3, label = name, zorder=3)
    
    ax.set_xlabel('Epochs', fontweight='bold')
    ax.set_ylabel('Gradient Norm', fontweight='bold')

    if title:
        ax.set_title(title, fontweight='bold')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.grid(axis='y', linestyle='--', alpha=0.6, zorder = 0)

    ax.legend(loc='center left', fontsize=8, frameon=False, bbox_to_anchor=(1.05, 0.5))
    plt.subplots_adjust(right=0.85)  # Adjust the right margin to make space for the legend
    plt.savefig(outputfile, bbox_inches='tight', dpi=300)
    plt.close()

def plot_gradient_layer(gradients, outputfile, title = None):
    """
    Input is a dictionary where keys are experiment names and values are pandas DataFrames with columns corresponding to layers and rows corresponding to epochs. Each cell contains the gradient norm for that layer at that epoch. 
    This function will average the gradient norms across epochs for each layer and plot them as a bar chart for each experiment.
    """
    n = len(gradients)
    n_cols = math.ceil(math.sqrt(n))
    n_rows = math.ceil(n / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3*n_cols, 4*n_rows), sharey=True, sharex=True)
    axes = axes.flatten()

    for i in range(n): 
        name = list(gradients.keys())[i]
        gradient_history = gradients[name]
        layer_means = gradient_history.mean(axis=0)

        ax = axes[i]
        ax.bar(layer_means.index, layer_means.values, color=cc.glasbey_dark[:len(layer_means)], edgecolor='black', zorder=3)
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        ax.set_title(name.replace('_', ' '), fontweight='bold', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.text(0.5, 0.04, 'Layers', ha='center', fontweight='bold')
    fig.text(0.04, 0.5, 'Average Gradient Norm', va='center', rotation='vertical', fontweight='bold')
    
    if title:
        plt.suptitle(title, fontweight='bold', fontsize=16)

    plt.tight_layout(rect=[0.05, 0.05, 1, 0.95])
    
    plt.savefig(outputfile, bbox_inches='tight', dpi=300)
    plt.close()


def heatmap(y_test: list, y_pred: list, outputfile: str): 
    """
    Creates a heatmap of the confusion matrix for the predictions made by a model.

    Parameters:
    - y_test (list): the true targets
    - y_pred (list): the predicted targets
    - outputfile (str): the path to save the heatmap to

    Returns:
    - None
    """

    counts = Counter(y_test)
    sorted_labels = sorted(counts, key=lambda x: counts.get(x, 0), reverse=True)

    cm = confusion_matrix(y_test, y_pred, labels=sorted_labels)

    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    true_totals = np.sum(cm, axis=1) #Total actual counts
    pred_totals = np.sum(cm, axis=0) #Total predicted counts

    true_total_labels = [f"{label} ({n})" for label, n in zip(sorted_labels, true_totals)]
    pred_total_labels = [f"{label} ({n})" for label, n in zip(sorted_labels, pred_totals)]

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_percent, annot=True, fmt=".0f", cmap='Blues', xticklabels=pred_total_labels, yticklabels=true_total_labels, cbar_kws={'label': 'Percentage (%)'})
    plt.xlabel('Predicted (Total)', fontweight='bold')
    plt.ylabel('True (Total)', fontweight='bold')

    plt.savefig(outputfile, bbox_inches='tight', dpi=300)
    plt.close()

def plot_ROC_PR_curve(df: pd.DataFrame, labels: list, method: str, outputfile: str, n_classes: int = 26):
    assert method in ['ROC', 'PR'], "Method must be either 'ROC' or 'PR'"
    if len(labels) == 1: 
        assert labels[0] == 'Micro-Average', "If only one label is provided, it must be 'Micro-Average' for micro-averaged ROC or PR curve."
    else: 
        assert len(labels) == n_classes, f"If multiple labels are provided, there must be one for each class. Expected {n_classes}, got {len(labels)}." 
    

    probabilities = np.array(df[[f'logit_{i}' for i in range(n_classes)]].values)
    true_labels = np.eye(n_classes)[df['true_class']]

    if method == 'ROC':
        x, y, cal_auc = {}, {}, {}
        if len(labels) == 1:
            x[0], y[0], _ = roc_curve(true_labels.ravel(), probabilities.ravel())
            cal_auc[0] = auc(x[0], y[0])
        else: 
            for i in range(n_classes):
                x[i], y[i], _ = roc_curve(true_labels[:, i], probabilities[:, i])
                cal_auc[i] = auc(x[i], y[i])

    if method == 'PR':
        x, y, cal_auc = {}, {}, {}

        if len(labels) == 1:
            x[0], y[0], _ = precision_recall_curve(true_labels.ravel(), probabilities.ravel())
            cal_auc[0] = average_precision_score(true_labels, probabilities, average='micro')
        else: 
            for i in range(n_classes):
                x[i], y[i], _ = precision_recall_curve(true_labels[:, i], probabilities[:, i])
                cal_auc[i] = average_precision_score(true_labels[:, i], probabilities[:, i])

    fig, ax = plt.subplots(figsize=(6.5, 6))
    
    lw = 2 if len(labels) == 1 else 1.5 # Make the line width thicker for the average curve

    for i, label in enumerate(labels): 
        ax.plot(x[i], y[i], lw=lw, color=cancertype_colormap[label], label=f'{label} (AUC={cal_auc[i]:.2f})', zorder=4)

    ax.plot([0, 1], [0, 1] if method == 'ROC' else [1, 0], color='navy', lw=1, linestyle='--', zorder=3)    
    ax.set_xlabel('False Positive Rate' if method == 'ROC' else 'Recall', fontweight='bold')
    ax.set_ylabel('True Positive Rate' if method == 'ROC' else 'Precision', fontweight='bold')

    if len(labels) > 1:
        ax.legend(bbox_to_anchor=(1.1, 1), loc='upper left', fontsize=8, frameon=False)
    else: 
        ax.legend(loc='best', frameon=False)
    
    ax.grid(alpha=0.6, linestyle='--', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.savefig(outputfile, bbox_inches='tight', dpi=300)
    plt.close()

