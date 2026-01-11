import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def tsne_plot(data):
    tsne = TSNE(n_components=3, perplexity=min(30, len(data)-1))
    reduced = tsne.fit_transform(data)

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(reduced[:,0], reduced[:,1], reduced[:,2])
    plt.show()
