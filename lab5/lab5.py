import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from scipy.spatial.distance import cdist

# np.random.seed(2137)

def zaszum(kanal, p):
    wynik = kanal.flatten()
    ile = int(p * wynik.size)

    indeksy = np.random.choice(wynik.size, ile, replace=False)
    wynik[indeksy] = 255

    indeksy = np.random.choice(wynik.size, ile, replace=False)
    wynik[indeksy] = 0

    return wynik.reshape(kanal.shape)

def filtr_usredniajacy(obraz, k):
    wysokosc = obraz.shape[0]
    szerokosc = obraz.shape[1]
    r = k // 2

    wynik = obraz.copy()

    for i in range(r, wysokosc - r):
        for j in range(r, szerokosc - r):
            fragment = obraz[i - r:i + r + 1, j - r:j + r + 1]
            wynik[i, j] = np.mean(fragment)

    return wynik

def filtr_medianowy(obraz, k):
    wysokosc = obraz.shape[0]
    szerokosc = obraz.shape[1]
    r = k // 2

    wynik = obraz.copy()

    for i in range(r, wysokosc - r):
        for j in range(r, szerokosc - r):
            for c in range(3):
                fragment = obraz[i - r:i + r + 1, j - r:j + r + 1, c]
                wynik[i, j, c] = np.median(fragment)

    return wynik

def filtr_wektorowy(obraz, k):
    wysokosc = obraz.shape[0]
    szerokosc = obraz.shape[1]
    r = k // 2

    wynik = obraz.copy()

    for i in range(r, wysokosc - r):
        for j in range(r, szerokosc - r):
                fragment = obraz[i - r:i + r + 1, j - r:j + r + 1, :]

                wektory = fragment.reshape(k * k, 3)
                odleglosci = cdist(wektory, wektory)

                sumy = np.sum(odleglosci, axis=1)
                najlepszy = np.argmin(sumy)

                wynik[i, j] = wektory[najlepszy]

    return wynik

# Zadanie 1
fig1, ax1 = plt.subplots(1, 3)

obraz = data.chelsea()
czerwony = obraz[:, :, 0]
male = czerwony[::3, ::3]

ax1[0].imshow(male, cmap='gray')
ax1[0].set_title('czerwony kanal')

zaszumiony = zaszum(male, 0.1)

ax1[1].imshow(zaszumiony, cmap='gray')
ax1[1].set_title('szum impulsowy')

odszumiony = filtr_usredniajacy(zaszumiony, 9)

ax1[2].imshow(odszumiony, cmap='gray')
ax1[2].set_title('filtr usredniajacy')

plt.tight_layout()
plt.savefig('zad1.png')

# Zadanie 2
fig2, ax2 = plt.subplots(3, 4)

kolorowy = obraz[::3, ::3, :]
poziomy = [0.1, 0.2, 0.3]
rozmiary = [3, 5, 9]

for w in range(3):
    p = poziomy[w]

    zaszumiony = kolorowy.copy()

    for c in range(3):
        zaszumiony[:, :, c] = zaszum(kolorowy[:, :, c], p)

    ax2[w, 0].imshow(zaszumiony)
    ax2[w, 0].set_ylabel('noise level = ' + str(p))
    ax2[0, 0].set_title('zaszumiony')

    for n in range(3):
        k = rozmiary[n]
        odszumiony = filtr_medianowy(zaszumiony, k)
        ax2[w, n + 1].imshow(odszumiony)
        ax2[0, n + 1].set_title('filtr medianowy | k = ' + str(k))

plt.tight_layout()
plt.savefig('zad2.png')

# Zadanie 3
fig3 , ax3 = plt.subplots(3, 3)

poziomy = [0.1, 0.2, 0.3]

for w in range(3):
    p = poziomy[w]

    zaszumiony = kolorowy.copy()
    for c in range(3):
        zaszumiony[:, :, c] = zaszum(kolorowy[:, :, c], p)

    medianowy = filtr_medianowy(zaszumiony, 9)
    wektorowy = filtr_wektorowy(zaszumiony, 7)

    ax3[w, 0].imshow(zaszumiony)
    ax3[w, 0].set_ylabel('noise level = ' + str(p))
    ax3[w, 1].imshow(medianowy)
    ax3[w, 2].imshow(wektorowy)

ax3[0, 0].set_title('zaszumiony')
ax3[0, 1].set_title('filtr medianowy')
ax3[0, 2].set_title('wektorowy filtr medianowy')

plt.tight_layout()
plt.savefig('zad3.png')
plt.show()