"""Plot only measured training and validation statistics from completed epochs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

def plot(folder):
    history=json.loads((folder/"training_history.json").read_text())
    if not history: raise ValueError("No completed epochs in training history")
    epochs=[row["epoch"] for row in history]
    for metric,title,ylabel,filename in [
        ("loss","Multi-task training loss","Weighted multi-task loss","loss_curves.png"),
        ("accuracy","Category classification accuracy","Accuracy","accuracy_curves.png")]:
        fig,ax=plt.subplots(figsize=(7,4.2),layout="constrained")
        for split,color in [("train","#326999"),("validation","#be572b")]:
            ax.plot(epochs,[row[split][metric] for row in history],label=split.capitalize(),
                    color=color,marker="o",markersize=4)
        ax.set(title=title,xlabel="Epoch",ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if metric=="accuracy":
            ax.set_ylim(0,1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.18)
        ax.legend()
        fig.savefig(folder/filename,dpi=150)
        plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"benchmarks/results/phase2")
    plot(parser.parse_args().results)

