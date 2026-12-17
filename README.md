# Multi-Fidelity Physics-Informed Neural Network

A PyTorch demonstration of a multi-fidelity physics-informed neural network (MF-PINN) that predicts concrete compressive strength from the water/cement (w/c) ratio. Final project for ECE 491, built with Max Ernenwein.

![MF-PINN output compared with the measured data, the low-fidelity data and the correction network](images/MF_PINN_vs_LF_HF.png)

## What it does

The notebook predicts compressive strength from one input, the water/cement ratio, by combining three sources of information:

- **High fidelity:** measured compressive strengths from `Concrete Compressive Strength.csv`.
- **Low fidelity:** an analytical estimate, 1000 / (3.5 × w/c), with Gaussian noise (standard deviation 0.05) added, evaluated at the dataset's 706 w/c ratios.
- **Physics:** the relation 984 / 4^(w/c), evaluated at 100 w/c ratios from 0.225 to 0.9 and used as an extra loss term.

## Multi-fidelity approach

Two networks are trained together:

1. `net_lf` learns the low-fidelity data.
2. `net_corr` learns a correction. The multi-fidelity prediction is `net_lf(w/c) + net_corr(w/c)`, and it is fit to the measured strengths.
3. The physics term is the mean difference between 984 / 4^(w/c) and the output of `net_corr` at the 100 physics points.

The training loss weights the three parts:

```
loss = 0.15 × low-fidelity MSE + 0.4 × high-fidelity MSE + 0.45 × physics term
```

Each network has one input, five hidden layers of 32 units with LeakyReLU activations and dropout (p = 0.4), and one output. Training uses Adam with a learning rate of 1e-4 for 6,000 epochs and prints the loss every 500 epochs.

## Dataset

`Concrete Compressive Strength.csv` holds the 706 samples aged 28 days or more from the [Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) in the UCI Machine Learning Repository, which has 1,030 samples in all, plus one added column. Its columns are cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate, age (days), concrete compressive strength and the added water/cement ratio. In every row, that last column equals water / (cement + blast furnace slag + fly ash). The model uses only that column as input and the compressive strength as the target.

The dataset comes from I-Cheng Yeh, "Modeling of strength of high performance concrete using artificial neural networks," *Cement and Concrete Research*, vol. 28, no. 12, pp. 1797-1808, 1998.

## Result

The notebook's last cell plots the measured training data (red points), the low-fidelity data and the low-fidelity network's output (green), the correction network on its own (red line) and the combined MF-PINN output (black) against the w/c ratio, and saves the figure as `MF_PINN_vs_LF_HF.svg`. The green points also include 20,000 points from 1000 / 3.5^(w/c), in three ranges between 0.225 and 0.9, that the notebook generates for this plot only; training doesn't use them. The image at the top of this page is that figure, taken from the notebook's saved output. The notebook reports the training loss only; it does not compute a separate test metric.

## Stack

Python, PyTorch, NumPy, pandas, Matplotlib and Jupyter. The notebook was made in Google Colab.

## How to run

```bash
git clone https://github.com/Alexm-picard/Multi-Fidelity-Physics-Informed-Neural-Network.git
cd Multi-Fidelity-Physics-Informed-Neural-Network
python -m venv .venv
source .venv/bin/activate
pip install torch numpy pandas matplotlib jupyter
jupyter notebook ECE_491_Final_Project_Max_Ernenwein_Alex_Picard.ipynb
```

Run all cells. The notebook reads `Concrete Compressive Strength.csv` from the folder it runs in, so in Google Colab upload the CSV first. It uses a GPU if PyTorch finds one and the CPU otherwise. It writes `model_lf.pt`, `model_corr.pt` and `MF_PINN_vs_LF_HF.svg`.

## Credits

Built with Max Ernenwein for ECE 491.
