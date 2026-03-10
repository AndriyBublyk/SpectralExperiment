# SpectralExperiment

SpectralExperiment is a small research toolkit created for a single purpose: To study gradient behavior in simple Recurrent Neural Networks and to highlight one of the well known problems in the architecture of Vanilla RNN. This project explores how the largest absolute eigenvalue of the hidden layer weight matrix, more commonly known as the spectral radius, affects gradient stability over time. This repo is mainly intended for beginners in Deep Learning, as well as enthusiasts who want to move further in understanding the details and subtleties of how Vanilla RNNs work on a fixed number of datasets, and later compare them with more optimized models of this class, such as Long Short-Term Memory (LSTM) and Gated Recurrent Units (GRU).


## Hypothesis

In simple terms, when the spectral radius rho is greater than one, backpropagated gradients tend to grow exponentially. When rho is smaller than one, the gradients instead vanish exponentially. The product of Jacobians across time steps behaves approximately like rho^t, so if rho > 1, the gradients quickly explode, and if rho < 1, they decay over time.


## Description Notes

For this experiment, I wrote a basic recurrent model from scratch using NumPy. The goal was to give the reader a better understanding of how neural network architectures and their underlying mathematics work outside of widely used frameworks such as PyTorch or TensorFlow. By default, the analysis is performed on untrained networks, and the metrics used to examine the behavior of rho run in a standard configuration. However, for the sake of flexibility and possible future experiments that readers might want to explore, I also implemented a training module. Note that it is not fully optimized and may require further adjustments depending on your own needs.


## Adressing possible issues

Since GitHub has a file size limit, unfortunately, I had to remove the data from the repository. However, you can just download the datasets needed for the experiment from the links below and place them into the corresponding CSV files. 

Links:

1. https://www.kaggle.com/datasets/minhnguyendichnhat/ecl-dataset

2. https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTh1.csv

3. https://zenodo.org/records/4656548 


For `M4 dataset`, make sure you download the `m4_daily_dataset` in either `.zip` or `.tsf` format. Once downloaded, extract the files and locate all blocks that start with the label `T[number]`. From each block, only extract the numerical values, ignore all metadata, series lengths, and markers. After extracting the numerical data, split it into two separate CSV files: `M4d_wide.csv` with columns for each series, like `[D1, D2… DN]` with time steps represented as rows; `M4d_long.csv` with three columns: `series_id`, `t`, `value`. This will make it easier to use the data with SpectralExperiment for both wide and long format analyses.



## Getting Started


Before starting to use this toolkit, the user should understand what each command does, what arguments should be passed to it, and what kind of results it produces. Commands are executed from the root of the repository. Before running anything, activate your virtual environment `source .venv/bin/activate` and install the dependencies listed in `requirements.txt`:


```bash
python3 -m pip install -r requirements.txt
```


Make sure to double check that `LaTeX` is installed. If your local machine does not have it available, the code will not work because it is required for font rendering when generating plots. For simplicity reasons, I recommend using `BasicTex` instead of the full `MiKTeX/MacTeX`. Install the required packages with `tlmgr`:


```bash
brew install --cask basictex
sudo tlmgr install collection-latexrecommended collection-fontsrecommended latexmk
```


Once the installation is completed successfully, take a moment to review the CLI commands created to control SpectralExperiment through the terminal on your local machine.


`--dataset:` This command specifies the dataset you want to use. By default it is always set to `synthetic`, but you can switch it to `ecl`, `m4` and `ett` if needed;


`--data-path:` Here you provide the CSV path for existing datasets. The format is [folder_name]/[dataset_name];


`--seq-len:` This command sets the sequence length, which is 50 by default. You can adjust it depending on your preferences;


`--input-size` and `--output-size:` These are configurable parameters that define the input and output dimensions;


`--hidden-size:` The size of the hidden layer chosen for your experiment. By default it is set to 32;


`--rho-values:` A list of spectral radius values. Multiple values are specified one after another without commas;


`--n-seeds:` This CLI defines how many different seeds will be used in the experiment. The default value is 8, but you can adjust it according to your needs;


`--M:` This parameter sets how many random windows are taken per number of seeds. The default value is 5;


`--K:` That‘s a maximum temporal distance k used for gradient analysis during the session;


`--output-dir:` Creates a folder in the root directory where results are stored. By default it is named `results`, but you are free to rename it however you want;


`--do-train:` This command initializes an optional flag that signals the system that you want to run the training mode. When enabled, a short training is performed for each `rho` and `seed`, and the resulting models are saved for later analysis in `.npz` format;


`--load-model:` A second optional flag used together with the previous one. It points to a folder containing saved models in `.npz` format and is used when you want to analyze trained weights specifically;


`--do-saliency:` Calculates saliency and ERF only for the `ETT` dataset;


`--do-lookback:` a flag that launches an analysis of `seq_len` to error variations;


`--quick:` This command initializes a simplified experiment run mode with predefined default parameters, mainly intended for sanity check or/and quick debugging.


After the first experiment run with these commands, you will see that they save the run configuration, the main numerical representation of each `rho` for gradients across `k` and across the input, arrays of accumulated values across `seed` and `windows`, a table with decay rates for each `rho`, together with `R²` and `intercept` values, the`pearson` correlation between `log(rho)` and `slope`, consequently generating plots.



## Training Mode


I also implemented a training mode as a separate utility in case the user wants to observe how the spectral radius changes during the training process itself, or how the average gradient norm behaves over several gradient steps. This mode is lightweight and can be launched with the command `python -m training.train [CLIs]`. Unlike the `--do-train` used in the main experiment, this mode does not generate the full set of plots. Instead, the output will only include the training history file `history.json` and the model itself saved as `model.npz`. For this standalone training mode, a separate set of CLI commands is used:



`--data:` Responsible for selecting one of the four available datasets or the synthetic dataset;


`--seq-len:` Just a sequence length;


`--hidden-size`, `--train-steps`, `--M:` Are configurable parameters that define the setup for each specific training run of the model;


`--rho:` A flag responsible for setting the target spectral radius used when initializing the hidden layer weight matrix `W_hh`;


`--train-lr:` The parameter that defines the learning rate of the model;


`--seed:` As in the main CLI interface, this sets the seed for the training mode;


`--output-dir:` A command that defines the name of the folder created in the root directory where the results of the training run will be stored.




## Work-ready CLIs


For beginners who are not sure where to start, or for people who have not yet fully figured out how the SpectralExperiment interface works, I prepared a small list of commands with parameters that are already set and verified through testing. Running them in the terminal will launch the experiment and produce results that can be used for scientific analysis. After getting the first results, feel free to experiment with the parameters to simulate different scenarios and see how the system behaves under various conditions.


Commands for running the experiment without training:

```
python3 -m src.core --dataset ett --data-path data/ETTh1.csv --seq-len 96 --hidden-size 32 --rho-values 0.7 0.85 0.95 0.99 1.01 1.1 1.2 --n-seeds 8 --M 20 --output-dir results_for_ett
```

```
python3 -m src.core --dataset ecl --data-path data/ECL.csv --seq-len 240 --hidden-size 32 --rho-values 0.7 0.85 0.95 0.99 1.01 1.1 1.2 --n-seeds 8 --M 20 --output-dir results_for_ecl
```

```
python3 -m src.core --dataset m4 --data-path data/M4d_wide.csv --seq-len 96 --hidden-size 32 --rho-values 0.7 0.85 0.95 0.99 1.01 1.1 1.2 --n-seeds 8 --M 20 --output-dir results_for_m4_wide
```

```
python3 -m src.core --dataset m4 --data-path data/M4d_long.csv --seq-len 240 --hidden-size 32 --rho-values 0.7 0.85 0.95 0.99 1.01 1.1 1.2 --n-seeds 8 --M 20 --output-dir results_for_m4_long
```


Commands for running the experiment with training:

```
python3 -m src.core --dataset ett --data-path data/ETTh1.csv --seq-len 96 --hidden-size 32 --rho-values 0.7 0.85 0.95 0.99 1.01 1.1 1.2 --n-seeds 8 --M 20 --output-dir results_for_ett_t --do-train
```

```
python3 -m src.core --dataset ecl --data-path data/ECL.csv --seq-len 240 --hidden-size 32 --rho-values 0.7 0.85 0.95 0.99 1.01 1.1 1.2 --n-seeds 8 --M 20 --output-dir results_for_ecl_t --do-train
```

```
python3 -m src.core --dataset m4 --data-path data/M4d_wide.csv --seq-len 96 --hidden-size 32 --rho-values 0.7 0.85 0.95 0.99 1.01 1.1 1.2 --n-seeds 8 --M 20 --output-dir results_for_m4_wide_t --do-train
```

``` 
python3 -m src.core --dataset m4 --data-path data/M4d_long.csv --seq-len 240 --hidden-size 32 --rho-values 0.7 0.85 0.95 0.99 1.01 1.1 1.2 --n-seeds 8 --M 20 --output-dir results_for_m4_long_t --do-train
```



## File Structure 


```
.
├── LICENSE.md
├── README.md
├── requirements.txt
├── data/
│   ├── ECL.csv
│   ├── ETTh1.csv
│   ├── M4d_long.csv
│   └── M4d_wide.csv
├── src/
│   ├── __init__.py
│   ├── core.py        
│   ├── data.py         
│   └── model.py       
├── training/
│   ├── __init__.py
│   ├── io.py          
│   └── train.py       
```




## Final Notes

Last but not least, I want to mention that the SpectralExperiment project is an example of research code. It is not fully optimized, it does not follow well known architectural or design patterns, and it is not recommended for use outside of a research environment. This toolkit can be forked and modified for experiments with other models and with different features of Deep Learning architectures. And most importantly, do not forget that studying neural networks should not feel like a boring routine. Use your creativity, experiment more, and have fun ;)

                                        — Andriy 



## Cite

```bibtex 
@misc{spectralexperiment,
  author = {Andriy Bublyk},
  title = {SpectralExperiment: Towards studying vanishing and exploding gradients in vanilla RNNs},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/AndriyBublyk/SpectralExperiment}
}
```




## License

MIT