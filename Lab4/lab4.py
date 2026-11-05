import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from scipy import ndimage

# Zadanie 1

obraz = data.chelsea()
mono = np.mean(obraz, axis=2)

fig1, ax1 = plt.subplots(3, 2)

S1 = np.array([[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]])

korelacja_scipy = ndimage.correlate(mono, S1)
konwolucja_scipy = ndimage.convolve(mono, S1)

ax1[0, 0].imshow(korelacja_scipy, cmap='gray')
ax1[0, 0].set_title('Korelacja scipy')
ax1[0, 1].imshow(konwolucja_scipy, cmap='gray')
ax1[0, 1].set_title('Konwolucja scipy')

# Zadanie 2

def korelacja(obraz, jadro):
    wysokosc = obraz.shape[0]
    szerokosc = obraz.shape[1]
    rozmiar = jadro.shape[0]
    r = rozmiar // 2

    wynik = obraz.copy()

    for i in range(r, wysokosc - r):
        for j in range(r, szerokosc - r):
            fragment = obraz[i - r:i + r + 1, j - r:j + r + 1]

            wynik[i, j] = np.sum(fragment * jadro)

    return wynik

def konwolucja(obraz, jadro):
    odbite = np.flip(jadro)
    return korelacja(obraz, odbite)

korelacja_wlasna = korelacja(mono, S1)
konwolucja_wlasna = konwolucja(mono, S1)

ax1[1, 0].imshow(korelacja_wlasna, cmap='gray')
ax1[1, 0].set_title('Korelacja wlasna')
ax1[1, 1].imshow(konwolucja_wlasna, cmap='gray')
ax1[1, 1].set_title('Konwolucja wlasna')

roznica_korelacja = abs(korelacja_wlasna - korelacja_scipy)
roznica_konwolucja = abs(konwolucja_wlasna - konwolucja_scipy)

ax1[2, 0].imshow(roznica_korelacja, cmap='gray')
ax1[2, 0].set_title('Roznica korelacja wlasna vs scipy')
ax1[2, 1].imshow(roznica_konwolucja, cmap='gray')
ax1[2, 1].set_title('Roznica konwolucja wlasna vs scipy')

plt.tight_layout()
plt.savefig('zad1_2.png')

# Zadanie 3

fig2, ax2 = plt.subplots(2, 2)

ax2[0,0].imshow(mono, cmap ='gray', vmin=0, vmax=255)
ax2[0,0].set_title('Oryginal')

jadro = np.ones((7, 7)) / 49

rozmyty = konwolucja(mono, jadro)

ax2[0,1].imshow(rozmyty, cmap ='gray', vmin=0, vmax=255)
ax2[0,1].set_title('Rozmycie')

maska = mono - rozmyty

ax2[1, 0].imshow(maska, cmap='gray')
ax2[1, 0].set_title('Maska')

wyostrzony = mono + maska

ax2[1, 1].imshow(wyostrzony, cmap='gray', vmin=0, vmax=255)
ax2[1, 1].set_title('Unsharp masking')

plt.tight_layout()
plt.savefig('zad3.png')
