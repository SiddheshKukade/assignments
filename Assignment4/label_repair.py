import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

# from kmeans_scratch import kmeans, kmeans_single, _sqdist

SEED = 0
d = load_digits()
X = d.data / 16.0
y = d.target

rows = []
for K in [4, 6, 8, 10, 12, 14, 16]:
    C, lab, wcss, _ = kmeans(X, K, n_init=10, seed=SEED)
    runs = [kmeans_single(X, K, np.random.default_rng(100 + s))[1] for s in range(8)]
    aris = [adjusted_rand_score(runs[i], runs[j]) for i in range(8) for j in range(i + 1, 8)]
    rows.append((K, wcss, silhouette_score(X, lab), np.mean(aris), np.std(aris),
                 adjusted_rand_score(y, lab), normalized_mutual_info_score(y, lab)))
    print("K=%2d WCSS=%.0f sil=%.3f stab=%.3f+-%.3f ARI(y)=%.3f NMI(y)=%.3f" % rows[-1])

R = np.array(rows)

fig, ax = plt.subplots(1, 3, figsize=(10, 3))
ax[0].plot(R[:, 0], R[:, 1])
ax[0].set_title("WCSS")

ax[1].plot(R[:, 0], R[:, 2])
ax[1].set_title("Silhouette")

ax[2].plot(R[:, 0], R[:, 3])
ax[2].set_title("Stability")

plt.savefig("p2_choose_k.png")
plt.show()

# final K = 10 analysis
K = 10
C, lab, _, _ = kmeans(X, K, n_init=20, seed=SEED)

M = np.zeros((K, 10), int)
for c, t in zip(lab, y):
    M[c, t] += 1

print(M)
print("purity", np.round(M.max(1) / M.sum(1), 2))

D = np.sqrt(np.maximum(_sqdist(X, C), 0))
Ds = np.sort(D, 1)
ratio = Ds[:, 0] / Ds[:, 1]

print("frac ambiguous (>0.9): %.3f" % (ratio > 0.9).mean())

for t in range(10):
    print("digit", t, "frac>0.9 %.3f" % (ratio[y == t]).mean())

pca = PCA(2, random_state=SEED).fit(X)
Z = pca.transform(X)
Zc = pca.transform(C)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))

ax[0].scatter(Z[:, 0], Z[:, 1], c=lab, s=10)
ax[0].scatter(Zc[:, 0], Zc[:, 1], c="black", marker="x", s=50)
ax[0].set_title("Clusters")

ax[1].scatter(Z[:, 0], Z[:, 1], c=y, s=10)
ax[1].set_title("Actual digits")

plt.savefig("p2_pca_clusters.png")
plt.show()
