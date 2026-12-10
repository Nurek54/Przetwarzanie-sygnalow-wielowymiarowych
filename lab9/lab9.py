import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage import io
from scipy.fft import dctn, idctn

def na_uint8(obraz):
    obraz = np.clip(obraz, 0, 255)
    return obraz.astype(np.uint8)

def przez_jpeg(obraz, nazwa_pliku):
    io.imsave(nazwa_pliku, obraz)
    return io.imread(nazwa_pliku)

# Zadanie 1
def pokaz_bity(ax, obraz, wiersz, nazwa):
    ax[wiersz, 0].imshow(obraz, cmap='gray')
    ax[wiersz, 0].set_title('obraz z ' + nazwa + ', bity 7:0')

    for i in range(7):
        bit = 6 - i
        ograniczony = obraz % 2 ** (bit + 1)
        ax[wiersz, i + 1].imshow(ograniczony, cmap='gray')
        ax[wiersz, i + 1].set_title('bity ' + str(bit) + ':0')

fig1, ax1 = plt.subplots(2, 8, figsize = (24, 9))

obraz = io.imread('ordinary_cat.png')
print('typ obrazu:', obraz.dtype)

pokaz_bity(ax1, obraz, 0, '.png')

obraz_jpg = przez_jpeg(obraz, 'cat.jpg')
pokaz_bity(ax1, obraz_jpg, 1, '.jpeg')

plt.tight_layout()
plt.savefig('zad1.png')

# Zadanie 2
def wersje(obraz):
    bez_zmian = obraz.copy()

    maska = obraz.copy()
    maska[:, 120:160] = 0

    szum = obraz + np.random.uniform(0, 30, obraz.shape)
    szum = na_uint8(szum)

    jasny = obraz.astype(float) + 55
    jasny = na_uint8(jasny)

    jpeg = przez_jpeg(obraz, 'wersja.jpg')

    gauss = gaussian_filter(obraz.astype(float), sigma = 5)
    gauss = na_uint8(gauss)

    return [bez_zmian, maska, szum, jasny, jpeg, gauss]

nazwy = ['bez zmian', 'maska', 'szum', 'rozjasnienie', 'jpeg', 'gauss']

fig2, ax2 = plt.subplots(2, 6, figsize = (24, 9))

lista = wersje(obraz)

for n in range(6):
    ax2[0, n].imshow(lista[n], cmap='gray')
    ax2[0, n].set_title(nazwy[n])

    znak = lista[n] % 2
    ax2[1, n].imshow(znak, cmap='gray')

ax2[0, 0].set_ylabel('obraz')
ax2[1, 0].set_ylabel('najmlodszy bit')

plt.tight_layout()
plt.savefig('zad2.png')

# Zadanie 3
znak_wodny = obraz % 2

obraz_float = obraz.astype(float)
dct = dctn(obraz_float, norm='ortho')
dct_oryginal = dct.copy()

dct = dct + znak_wodny * 10

obraz_znak = idctn(dct, norm='ortho')
obraz_znak = na_uint8(obraz_znak)

fig3, ax3 = plt.subplots(3, 6, figsize=(24, 9))

lista = wersje(obraz_znak)

for n in range(6):
    ax3[0, n].imshow(lista[n], cmap='gray')
    ax3[0, n].set_title(nazwy[n])

    dct_wersji = dctn(lista[n].astype(float), norm='ortho')
    ax3[1, n].imshow(np.log(np.abs(dct_wersji) + 1), cmap='gray')

    odczytany = dct_wersji - dct_oryginal
    ax3[2, n].imshow(odczytany, cmap='gray', vmin=-10, vmax=10)

ax3[0, 0].set_ylabel('obraz')
ax3[1, 0].set_ylabel('DCT obrazu')
ax3[2, 0].set_ylabel('odczytany znak')

plt.tight_layout()
plt.savefig('zad3.png')
plt.show()
