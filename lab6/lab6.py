import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from skimage.draw import disk

def pokaz_fft(obraz, nazwa_pliku):
    fig, ax = plt.subplots(2, 3)

    ax[0, 0].imshow(obraz, cmap='magma')
    ax[0, 0].set_title("original")

    fft = np.fft.fft2(obraz)
    fft = np.fft.fftshift(fft)

    real = np.log(np.abs(fft.real) + 1)
    ax[0, 1].imshow(real, cmap='magma')
    ax[0, 1].set_title("real")

    imag = np.log(np.abs(fft.imag) + 1)
    ax[0, 2].imshow(imag, cmap='magma')
    ax[0, 2].set_title("imag")

    faza = np.arctan2(fft.imag, fft.real)
    ax[1, 0].imshow(faza, cmap='magma')
    ax[1, 0].set_title('phase')

    magnituda = np.log(np.abs(fft) + 1)
    ax[1, 1].imshow(magnituda, cmap='magma')
    ax[1, 1].set_title('magnitude')

    odwrotna = np.fft.ifftshift(fft)
    odwrotna = np.fft.ifft2(odwrotna)
    odwrotna = odwrotna.real
    ax[1, 2].imshow(odwrotna, cmap='magma')
    ax[1, 2].set_title('inverse')

    plt.tight_layout()
    plt.savefig(nazwa_pliku)

def normalizuj(obraz):
    obraz = obraz - np.min(obraz)
    obraz = obraz / np.max(obraz)
    return obraz

# Zadanie 1
obraz1 = np.zeros((1000, 1000))
obraz1[500:520, 460:550] = 1

pokaz_fft(obraz1, "zad1.png")

# Zadanie 2
x = np.linspace(0, 15, 1000)
X, Y = np.meshgrid(x, x)

amplitudy = [2, 5, 3, 7, 1]
katy = [0.5, 1.3, 2.2, 3.7, 4.9]
dlugosci = [3, 6, 2, 9, 5]

obraz2 = np.zeros((1000, 1000))

for amplituda, kat, dlugosc in zip(amplitudy, katy, dlugosci):
    obraz2 = obraz2 + amplituda * np.sin(2 * np.pi * (X * np.cos(kat) + Y * np.sin(kat)) / dlugosc)

obraz2 = normalizuj(obraz2)
pokaz_fft(obraz2, "zad2.png")

# Zadanie 3
obraz3 = data.chelsea()
mono = np.mean(obraz3, axis=2)

fft = np.fft.fft2(mono)
fft = np.fft.fftshift(fft)

wysokosc = mono.shape[0]
szerokosc = mono.shape[1]
promien = min(wysokosc, szerokosc) // 10

maska = np.zeros((wysokosc, szerokosc))
wiersze, kolumny = disk((wysokosc // 2, szerokosc // 2), promien, shape=mono.shape)
maska[wiersze, kolumny] = 1

fft = fft * maska
magnituda = np.log(np.abs(fft) + 1)
fft = np.fft.ifftshift(fft)

czerwony = np.fft.ifft2(fft.real).real
zielony = np.fft.ifft2(1j * fft.imag).real
niebieski = np.fft.ifft2(fft).real

czerwony = normalizuj(czerwony)
zielony = normalizuj(zielony)
niebieski = normalizuj(niebieski)

kolorowy = np.zeros((wysokosc, szerokosc, 3))
kolorowy[:, :, 0] = czerwony
kolorowy[:, :, 1] = zielony
kolorowy[:, :, 2] = niebieski

fig3, ax3 = plt.subplots(2, 3)

ax3[0, 0].imshow(mono, cmap='gray')
ax3[0, 0].set_title('oryginal')

ax3[0, 1].imshow(magnituda)
ax3[0, 1].set_title('magnituda po filtracji')

ax3[0, 2].imshow(kolorowy)
ax3[0, 2].set_title('obraz barwny')

ax3[1, 0].imshow(czerwony, cmap='Reds_r')
ax3[1, 0].set_title('kanal czerwony')
ax3[1, 1].imshow(zielony, cmap='Greens_r')
ax3[1, 1].set_title('kanal zielony')
ax3[1, 2].imshow(niebieski, cmap='Blues_r')
ax3[1, 2].set_title('kanal niebieski')

plt.tight_layout()
plt.savefig('zad3.png')
plt.show()
