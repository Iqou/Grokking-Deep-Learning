# Grokking Deep Learning

For Tugas 2, I worked through Andrew W. Trask’s *Grokking Deep Learning* and put my code and notes in one Jupyter notebook per chapter. I started with a prediction that uses a single weight. Later, I trained convolutional and recurrent models, built a small autograd engine, and simulated federated learning. I kept the formulas next to the NumPy code and saved the outputs so the results are visible on GitHub.

## What I did in each chapter

| Chapter | Notebook | My work |
| --- | --- | --- |
| 01 | [Introducing deep learning](Chapter_01_introduction.ipynb) | Summarized what deep models learn and what I needed for the book. Set up an hourly baseline for a toy bike rental forecast. |
| 02 | [Fundamental concepts](Chapter_02_fundamental_concepts.ipynb) | Compared supervised and unsupervised learning, covered held-out evaluation, and worked out what k-means and nearest neighbors store as the training set grows. |
| 03 | [Forward propagation](Chapter_03_forward_propagation.ipynb) | Reproduced the sports predictions with scalar weights, dot products, and stacked matrices. Traced how changing one weight affected the output scores. |
| 04 | [Gradient descent](Chapter_04_gradient_descent.ipynb) | Compared hot-and-cold search with a gradient update and plotted how the learning rate affected convergence. |
| 05 | [Generalizing gradient descent](Chapter_05_generalizing_gradient_descent.ipynb) | Updated several weights at once, froze one weight, and checked the outer-product gradient. |
| 06 | [Backpropagation](Chapter_06_backpropagation.ipynb) | Computed gradients for both layers of the streetlight network. With ReLU it fit all four labels. With an identity activation it matched the least-squares loss of 0.125. |
| 07 | [Visualizing neural networks](Chapter_07_visualizing_neural_networks.ipynb) | Traced the streetlight prediction through individual connections, a layer diagram, and matrix shapes. |
| 08 | [Regularization and batching](Chapter_08_regularization_and_batching.ipynb) | Used mini-batches to train on clean and noisy MNIST labels, then compared early stopping and dropout. |
| 09 | [Activation functions](Chapter_09_activation_functions.ipynb) | Plotted activations and their slopes. Compared squared error and softmax on MNIST, then held softmax fixed to compare ReLU with tanh. |
| 10 | [Convolutional neural networks](Chapter_10_convolutional_neural_networks.ipynb) | Detected edges with a sliding kernel, trained shared filters for digit recognition, and checked how shifting a digit affected its feature maps. |
| 11 | [Word embeddings](Chapter_11_word_embeddings.ipynb) | Trained IMDb sentiment and context embeddings, retrieved similar reviews, and tested word analogies. |
| 12 | [Recurrent neural networks](Chapter_12_recurrent_neural_networks.ipynb) | Compared averaged word vectors with order-sensitive states. Trained a next-word model on bAbI and tested it on a reversed sentence. |
| 13 | [Automatic differentiation](Chapter_13_autograd_framework.ipynb) | Built an autograd engine, checked a shared parameter’s gradient, and trained feedforward and recurrent layers. |
| 14 | [Long short-term memory](Chapter_14_lstm_language_model.ipynb) | Compared vanilla RNN and LSTM character models on Shakespeare using truncated backpropagation. Tried a lower temperature when sampling text. |
| 15 | [Federated learning](Chapter_15_federated_learning.ipynb) | Trained a spam baseline, simulated federated averaging, and checked an encrypted aggregation round. |
| 16 | [Where to go from here](Chapter_16_where_to_go_from_here.ipynb) | Checked a NumPy model against micrograd and outlined how I could build on the math and reproduce a research experiment. |

I completed the “Try it yourself” exercise in every notebook and included the code, output, and a short explanation. For Chapters 1, 2, and 16, I focused the main sections on the reading and used the exercise to apply it in code. I included Chapter 16 to finish the book. The assignment schedule lists Chapters 1–15.

## How I ran the notebooks

I ran the notebooks on a CPU in Windows with Python 3.9.13, NumPy 2.0.2, Matplotlib 3.9.4, and Notebook 7.5.8. To rerun them, you need Git and Python 3.9 or later.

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

I ran the cells in order from top to bottom. For a quick check, start with Chapter 3. My first result there is a single-input prediction of `0.85`.

## The data I used

I kept the notebooks and their saved outputs at the repository root. I used [study_data.py](study_data.py) to download and verify the datasets for Chapters 8–12, 14, and 15. The first run needs internet access. Later runs can reuse the files in the local `.data/` cache.

- For Chapters 8–10, I used subsets of MNIST. I held out some of the original training rows for validation and used rows from the official test split to report test results.
- I used the book’s companion files for the IMDb reviews and bAbI task 1 in Chapters 11–12, Shakespeare in Chapter 14, and ham and spam messages in Chapter 15.
- I used fewer rows, features, or training steps in some experiments and recorded those choices in the notebooks. In Chapter 15, I simulated the clients and compared the decrypted result with the plaintext aggregate.
- I set random seeds for model initialization and data sampling. Exact scores can still vary with software versions and floating-point implementations.

## Sources and attribution

<p align="center">
  <img src="assets/grokking-deep-learning-cover.png" alt="Cover of Grokking Deep Learning by Andrew W. Trask" width="440">
  <br>
  <em>Cover design by Leslie Haimes. Manning Publications, 2019.</em>
</p>

I followed the theory and experiment sequence in Andrew W. Trask’s *Grokking Deep Learning* (Manning, 2019) and included chapter and page references alongside the NumPy reproductions. I used AI assistance to draft the explanations and help implement and check the code. The book and datasets remain subject to their respective source terms. [Manning book page](https://www.manning.com/books/grokking-deep-learning) · [Author’s companion code and data](https://github.com/iamtrask/Grokking-Deep-Learning)

I used the Grokking example as a reference for the chapter notebooks and the scikit-learn example for the linked chapter table and setup guide. [Grokking submission example](https://github.com/farrelrassya/GrokkingDeepLearning) · [Scikit-learn Cookbook example](https://github.com/ReLyf47/scikit-learn-cookbook)
