import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from scipy import ndimage

# Zadanie 1
obraz = data.chelsea()
mono = np.mean(obraz, axis=2)

fig1, ax1 = plt.subplots(3, 2, figsize=(10, 10))

# operator Sobela S1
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

# wlasna korelacja: dziala dla jadra dowolnej wielkosci (3x3, 7x7, ...)
def korelacja(obraz, jadro):
    wysokosc = obraz.shape[0]
    szerokosc = obraz.shape[1]
    r = jadro.shape[0] // 2         # "promien" jadra: dla 3x3 -> 1, dla 7x7 -> 3

    wynik = obraz.copy()            # piksele krawedziowe zostaja oryginalne

    for i in range(r, wysokosc - r):
        for j in range(r, szerokosc - r):
            # kawalek obrazu tej samej wielkosci co jadro, srodek w (i, j)
            fragment = obraz[i - r:i + r + 1, j - r:j + r + 1]
            # mnozymy element po elemencie i dodajemy wszystko
            wynik[i, j] = np.sum(fragment * jadro)

    return wynik


# wlasna konwolucja: to samo co korelacja, ale z jadrem odbitym w pionie i poziomie
def konwolucja(obraz, jadro):
    odbite = np.flip(jadro)
    return korelacja(obraz, odbite)


korelacja_wlasna = korelacja(mono, S1)
konwolucja_wlasna = konwolucja(mono, S1)

ax1[1, 0].imshow(korelacja_wlasna, cmap='gray')
ax1[1, 0].set_title('Korelacja wlasna')
ax1[1, 1].imshow(konwolucja_wlasna, cmap='gray')
ax1[1, 1].set_title('Konwolucja wlasna')

# roznica: wartosc bezwzgledna
roznica_kor = np.abs(korelacja_wlasna - korelacja_scipy)
roznica_konw = np.abs(konwolucja_wlasna - konwolucja_scipy)

ax1[2, 0].imshow(roznica_kor, cmap='gray')
ax1[2, 0].set_title('Roznica korelacja wlasna vs scipy')
ax1[2, 1].imshow(roznica_konw, cmap='gray')
ax1[2, 1].set_title('Roznica konwolucja wlasna vs scipy')

plt.tight_layout()
plt.savefig('zad1_2.png')

# Zadanie 3
fig3, ax3 = plt.subplots(2, 2, figsize=(10, 7))

ax3[0, 0].imshow(mono, cmap='gray', vmin=0, vmax=255)
ax3[0, 0].set_title('Oryginal')

# jadro rozmywajace 7x7: wszystkie wartosci rowne, suma = 1
jadro = np.ones((7, 7)) / 49

rozmyty = konwolucja(mono, jadro)

ax3[0, 1].imshow(rozmyty, cmap='gray', vmin=0, vmax=255)
ax3[0, 1].set_title('Rozmycie')

# maska = oryginal - rozmyty
maska = mono - rozmyty

ax3[1, 0].imshow(maska, cmap='gray')
ax3[1, 0].set_title('Maska')

# wyostrzenie = oryginal + maska
wyostrzony = mono + maska

ax3[1, 1].imshow(wyostrzony, cmap='gray', vmin=0, vmax=255)
ax3[1, 1].set_title('Unsharp masking')

plt.tight_layout()
plt.savefig('zad3.png')
plt.show()
