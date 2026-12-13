# Grokking Deep Learning

This is a chapter-by-chapter notebook collection for Tugas 2, based on Andrew W. Trask’s *Grokking Deep Learning*. It starts with scalar predictions and builds up to convolutional networks, language models, automatic differentiation and federated learning. The coding notebooks explain the formulas alongside the NumPy implementations and save their results for reading on GitHub.

## Learning path

| Chapter | Notebook | What it covers |
| --- | --- | --- |
| 01 | [Introducing deep learning](Chapter_01_introduction.ipynb) | What a deep model learns, which tasks suit it and the Python and math needed for the book. |
| 02 | [Fundamental concepts](Chapter_02_fundamental_concepts.ipynb) | Supervised and unsupervised learning, parametric and nonparametric models, and held-out evaluation. |
| 03 | [Forward propagation](Chapter_03_forward_propagation.ipynb) | Reproduce sports predictions with scalar weights, dot products and stacked matrices. |
| 04 | [Gradient descent](Chapter_04_gradient_descent.ipynb) | Compare hot-and-cold search with a derivative-based update, then plot how the learning rate affects convergence. |
| 05 | [Generalizing gradient descent](Chapter_05_generalizing_gradient_descent.ipynb) | Update multiple weights, freeze a feature weight and check an outer-product gradient. |
| 06 | [Backpropagation](Chapter_06_backpropagation.ipynb) | Work through the streetlight problem, use ReLU to fit the nonlinear labels and compute both layer gradients. |
| 07 | [Visualizing neural networks](Chapter_07_visualizing_neural_networks.ipynb) | Trace the same prediction through individual connections, a layer diagram and matrix shapes. |
| 08 | [Regularization and batching](Chapter_08_regularization_and_batching.ipynb) | Compare clean and noisy MNIST training, then test mini-batches, early stopping and dropout. |
| 09 | [Activation functions](Chapter_09_activation_functions.ipynb) | Plot hidden activations and their slopes, then compare squared-error scores with a softmax classifier on MNIST. |
| 10 | [Convolutional neural networks](Chapter_10_convolutional_neural_networks.ipynb) | Find edges with a sliding kernel and train shared filters for digit recognition. |
| 11 | [Word embeddings](Chapter_11_word_embeddings.ipynb) | Train IMDb sentiment embeddings, retrieve similar reviews, predict words from context and inspect analogies. |
| 12 | [Recurrent neural networks](Chapter_12_recurrent_neural_networks.ipynb) | Compare averaged word vectors with order-sensitive states and train a next-word model on bAbI. |
| 13 | [Automatic differentiation](Chapter_13_autograd_framework.ipynb) | Build an autograd engine, verify reused gradients and use it to train feedforward and recurrent layers. |
| 14 | [Long short-term memory](Chapter_14_lstm_language_model.ipynb) | Compare vanilla RNN and LSTM character models using truncated backpropagation on Shakespeare. |
| 15 | [Federated learning](Chapter_15_federated_learning.ipynb) | Train a spam baseline, simulate federated averaging and verify an encrypted aggregation round. |
| 16 | [Where to go from here](Chapter_16_where_to_go_from_here.ipynb) | Compare a NumPy model with micrograd, then plan how to strengthen the math and reproduce research. |

Every notebook includes a worked “Try it yourself” exercise, with code, saved outputs and an explanation. Chapters 1, 2 and 16 introduce their main topics through reading and apply them in the exercise. The assignment schedule lists Chapters 1–15. Chapter 16 covers the book’s final chapter.

## Run the notebooks

You need Git and Python 3.9 or later. The saved outputs were generated on Windows with Python 3.9.13, NumPy 2.0.2, Matplotlib 3.9.4 and Notebook 7.5.8. The examples run on a CPU.

Clone the repository and open its folder.

~~~bash
git clone https://github.com/Iqou/Grokking-Deep-Learning.git
cd Grokking-Deep-Learning
python -m venv .venv
~~~

On Windows, install the dependencies and start Jupyter with these PowerShell commands.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook
~~~

On macOS or Linux, use the environment’s Python executable.

~~~bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m notebook
~~~

Choose a notebook from the chapter table and run its cells from top to bottom. For a quick check, run Chapter 3. Its first result is a single-input prediction of `0.85`.

## Data and reproducibility

The notebooks and their saved outputs sit at the repository root. [study_data.py](study_data.py) downloads and verifies the datasets for Chapters 8–12, 14 and 15. The first run of those chapters needs internet access. Subsequent runs can reuse the files in the local `.data/` cache.

- Chapters 8–10 use subsets of MNIST. Validation uses separate training rows and test results use rows from the official test split.
- Chapters 11–12 use the companion IMDb review files and bAbI task 1. Chapter 14 uses the companion Shakespeare corpus. Chapter 15 uses the companion ham and spam files.
- Some experiments use fewer rows, features or training steps than the book. The notebooks state those choices so readers can interpret the metrics. Chapter 15 uses simulated clients and includes a numerical check against plaintext aggregation.
- The notebooks use fixed seeds for model initialization and data sampling. Exact scores can still vary with software versions and floating-point implementations.

## Sources and attribution

The theory and experiment sequence follow Andrew W. Trask, *Grokking Deep Learning* (Manning, 2019). The notebooks contain original NumPy reproductions with chapter and page references. AI assistance was used to draft the explanations and implement and check the reproductions. The book and datasets remain subject to their respective source terms. [Manning book page](https://www.manning.com/books/grokking-deep-learning) · [Author’s companion code and data](https://github.com/iamtrask/Grokking-Deep-Learning)

The submission layout draws on the chapter notebooks in the Grokking example and the linked learning path and setup guide in the scikit-learn example. [Grokking submission example](https://github.com/farrelrassya/GrokkingDeepLearning) · [Scikit-learn Cookbook example](https://github.com/ReLyf47/scikit-learn-cookbook)
