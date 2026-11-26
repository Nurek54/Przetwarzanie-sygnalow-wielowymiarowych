import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import balanced_accuracy_score

def normalizuj(obraz):
    obraz = obraz - np.min(obraz)
    obraz = obraz / np.max(obraz)
    return obraz

# Zadanie 1
print('Zadanie 1: ')
hsi = np.load('hsi_small.npy')
print('ksztalt obrazu:', hsi.shape)

fig1, ax1 = plt.subplots(2, 3)

pasma = [10, 100, 200]
piksele = [(25, 25), (200, 50), (150, 175)]

for n in range(3):
    pasmo = pasma[n]
    wiersz = piksele[n][0]
    kolumna = piksele[n][1]

    ax1[0, n].imshow(hsi[:, :, pasmo], cmap='gray')
    ax1[0, n].scatter(wiersz, kolumna, c='red')
    ax1[0, n].set_title('band: ' + str(pasmo))

    sygnatura = hsi[wiersz, kolumna, :]
    ax1[1,n].plot(sygnatura, c='red')
    ax1[1, n].scatter(pasmo, sygnatura[pasmo], c='blue', zorder = 3)
    ax1[1, n].set_title('pixel: ' + str(wiersz) + ', ' + str(kolumna))
    ax1[1, n].grid()

plt.tight_layout()
plt.savefig('zad1.png')

# Zadanie 2
print('Zadanie 2: ')
print('( ͡° ͜ʖ ͡°)')
wysokosc = hsi.shape[0]
szerokosc = hsi.shape[1]
liczba_pasm = hsi.shape[2]

rgb = np.zeros((wysokosc, szerokosc, 3))
rgb[:, :, 0] = normalizuj(hsi[:, :, 100])
rgb[:, :, 1] = normalizuj(hsi[:, :, 50])
rgb[:, :, 2] = normalizuj(hsi[:, :, 7])

fig2, ax2 = plt.subplots(1, 2)

ax2[0].imshow(rgb)
ax2[0].set_title('RGB')

X_all = hsi.reshape(wysokosc * szerokosc, liczba_pasm)

pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_all)

pca_obraz = X_pca.reshape(wysokosc, szerokosc, 3)
for c in range(3):
    pca_obraz[:, :, c] = normalizuj(pca_obraz[:, :, c])

ax2[1].imshow(pca_obraz)
ax2[1].set_title('PCA')

plt.tight_layout()
plt.savefig('zad2.png')

# Zadanie 3
print('Zadanie 3: ')
gt = np.load('hsi_small_gt.npy')
print('ksztalt etykiet:', gt.shape)

y = gt.reshape(wysokosc * szerokosc)
print('liczba klas:', len(np.unique(y)))
X_rgb = rgb.reshape(wysokosc * szerokosc, 3)

reprezentacje = [X_rgb, X_pca, X_all]
nazwy = ['RGB', 'PCA', 'All']

rskf = RepeatedStratifiedKFold(n_repeats=5, n_splits=2, random_state=2137)

wyniki = np.zeros((3, 10))

for r in range(3):
    X = reprezentacje[r]

    fold = 0
    for train, test in rskf.split(X, y):
        klasyfikator = GaussianNB()
        klasyfikator.fit(X[train], y[train])
        przewidziane = klasyfikator.predict(X[test])

        wyniki[r, fold] = balanced_accuracy_score(y[test], przewidziane)
        fold = fold + 1

for r in range(3):
    srednia = np.mean(wyniki[r])
    odchylenie = np.std(wyniki[r])
    print(nazwy[r] + ' ' + '%.3f' % srednia + ' ' + '%.3f' % odchylenie)

plt.show()
