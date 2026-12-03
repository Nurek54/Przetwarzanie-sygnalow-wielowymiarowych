import numpy as np
import matplotlib.pyplot as plt
from skimage import data

def padding(jadro, wysokosc, szerokosc):
    duze = np.zeros((wysokosc, szerokosc))
    k = jadro.shape[0]

    gora = wysokosc // 2 - k // 2
    lewo = szerokosc // 2 - k // 2

    duze[gora:gora + k, lewo:lewo + k] = jadro
    return duze

# Zadanie 1
fig1, ax1 = plt.subplots(3, 2)

obraz = data.chelsea()
mono = np.mean(obraz, axis=2)
mono = mono[:299, :451]

wysokosc = mono.shape[0]
szerokosc = mono.shape[1]

#print(wysokosc, szerokosc)

F = np.fft.fft2(mono)

ax1[0, 0].imshow(mono, cmap='gray')
ax1[0, 0].set_title('Original')

ax1[0, 1].imshow(np.log(np.abs(np.fft.fftshift(F)) + 1), cmap='magma')
ax1[0, 1].set_title('Fourier transform')

S1 = np.array([[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]])

sobel = padding(S1, wysokosc, szerokosc)

H = np.fft.fft2(np.fft.ifftshift(sobel))

ax1[1, 0].imshow(sobel, cmap='gray')
ax1[1, 0].set_title("Padded Sobel")

ax1[1, 1].imshow(np.abs(np.fft.fftshift(H)), cmap='magma')
ax1[1, 1].set_title('Fourier transform Sobel')

G = F * H

ax1[2, 0].imshow(np.log(np.abs(np.fft.fftshift(G)) + 1), cmap='magma')
ax1[2, 0].set_title('Fourier transform filtered')

wynik = np.fft.ifft2(G).real

ax1[2, 1].imshow(wynik, cmap='gray')
ax1[2, 1].set_title('Inverse transform filtered')

plt.tight_layout()
plt.savefig('zad1.png')

# Zadanie 2 i 3
g = plt.imread('filtered.png')
g = g[:, :, 0]

wysokosc = g.shape[0]
szerokosc = g.shape[1]

h = np.full((13, 13), -1.0)
for i in range(13):
    h[i, i] = 9
h = h / -39

h_pad = padding(h, wysokosc, szerokosc)

G = np.fft.fft2(g)
H = np.fft.fft2(np.fft.ifftshift(h_pad))

def zadanie2():
    fig, ax = plt.subplots(3, 2)

    ax[0, 0].imshow(g, cmap='gray')
    ax[0, 0].set_title('Degenerated')

    ax[0, 1].imshow(np.log(np.abs(np.fft.fftshift(G)) + 1), cmap='magma')
    ax[0, 1].set_title('Fourier transform')

    ax[1, 0].imshow(h_pad, cmap='gray')
    ax[1, 0].set_title('h')

    ax[1, 1].imshow(np.abs(np.fft.fftshift(H)), cmap='magma')
    ax[1, 1].set_title('H')

    F = G / H

    f = np.fft.ifft2(F).real

    ax[2, 0].imshow(np.log(np.abs(np.fft.fftshift(F)) + 1), cmap='magma')
    ax[2, 0].set_title('Deconvolved FT')

    ax[2, 1].imshow(f, cmap='gray')
    ax[2, 1].set_title('Deconvolved img')

    plt.tight_layout()
    plt.savefig('zad2.png')


def zadanie3(l):
    fig, ax = plt.subplots(3, 2)

    ax[0, 0].imshow(g, cmap='gray')
    ax[0, 0].set_title('Degenerated')

    ax[0, 1].imshow(np.log(np.abs(np.fft.fftshift(G)) + 1), cmap='magma')
    ax[0, 1].set_title('Fourier transform')

    ax[1, 0].imshow(h_pad, cmap='gray')
    ax[1, 0].set_title('h')

    ax[1, 1].imshow(np.abs(np.fft.fftshift(H)), cmap='magma')
    ax[1, 1].set_title('H')

    F = G / H * (1 / (1 + (l / (H** 2))))

    f = np.fft.ifft2(F).real

    ax[2, 0].imshow(np.log(np.abs(np.fft.fftshift(F)) + 1), cmap='magma')
    ax[2, 0].set_title('Deconvolved FT')

    ax[2, 1].imshow(f, cmap='gray')
    ax[2, 1].set_title('Deconvolved img')

    plt.tight_layout()
    plt.savefig('zad3.png')


zadanie2()
zadanie3(0.02)

plt.show()