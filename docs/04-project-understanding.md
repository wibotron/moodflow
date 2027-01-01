# Project Understanding: *MoodFlow*

Dokumen ini menjelaskan *kenapa* dan *bagaimana* di balik [Project Abstraction and Design](./02-project-abstraction.md). Urutan bacanya mengalir seperti perjalanan satu lagu: data mentah → `arousal` → fuzzy → vektor mood → rekomendasi → aplikasi.

> Semua angka pada contoh hitung adalah **ilustrasi** untuk memahami rumus, bukan hasil eksperimen. Angka yang berasal dari EDA mengikuti dokumen abstraksi.

## 1. Gambaran Besar

- Masalah:
  - user ingin lagu yang cocok dengan perasaannya **sekarang**.
  - collaborative filtering butuh riwayat interaksi -> gagal pada user baru (*cold-start*), dan dataset Moodify memang tidak punya riwayat tersebut.
  - model black-box bisa menebak mood, tetapi sulit menjawab "kenapa lagu ini?".
- Ide solusi:
  - mood manusia itu kabur dan bisa bercampur -> gunakan **Fuzzy Inference System (FIS)**.
  - setiap lagu diubah menjadi profil angka: 4 angka mood + 1 angka tekstur.
  - user menyatakan keinginannya dalam format angka yang sama.
  - rekomendasi = mencari lagu yang profilnya paling mirip.
- Alur end-to-end:

```mermaid
flowchart LR
  A[Data Moodify] --> B[Split 80/20]
  B --> C[Preprocessing]
  C --> D[Feature arousal]
  D --> E[Mood Profiling FIS]
  C --> F[Texture Index FIS]
  E --> G[Katalog profil lagu]
  F --> G
  H[Slider user] --> I[Skoring]
  G --> I
  I --> J[Playlist Static atau Transition]
```

- Hubungan tiga Research Question:
  - `RQ1` -> bagaimana *merepresentasikan* energi emosi (`arousal`) dengan benar.
  - `RQ2` -> bagaimana *bernalar* dari fitur audio menjadi mood dan tekstur.
  - `RQ3` -> bagaimana *memakai* hasil penalaran untuk rekomendasi.
  - rationale: kalau `arousal` salah, mood salah; kalau mood salah, playlist ikut salah.

## 2. Memahami Data Sebelum Rumus

- Satu baris data = satu lagu.
  - fitur utama: `valence`, `energy`, `loudness`, `tempo`, `danceability`, `acousticness`, `instrumentalness`, `liveness`, `speechiness`.
  - label: `mood` = `happy`, `energetic`, `calm`, `sad`.
- Keterbatasan dan akibat desainnya:

| Keterbatasan | Akibat bila diabaikan | Keputusan desain |
|---|---|---|
| label dari playlist user (subjektif) | batas mood dianggap tegas | output fuzzy (derajat), bukan satu kelas |
| `happy` mendominasi | model condong ke `happy` | stratified sampling, balanced metrics |
| fitur audio hanya estimasi Spotify | `valence` dipercaya penuh | tambah `acousticness` dan `danceability` |
| `calm` sering ber-`valence` rendah | `calm` terbaca `sad` | rule disambiguasi |
| tidak ada data interaksi | CF mustahil | content-based + metrik offline |
| `tempo == 0`, `loudness` -60 dB | skala Min-Max rusak | filter dan winsorization |

### 2.1 Split Dulu, Baru Fit

- Urutan: stratified 80/20 berdasarkan `mood` -> baru fit percentile, scaler, PCA, hyperparameter, dan batas membership function (MF) **pada train saja**.
- Intuisi: test set adalah soal ujian. Kalau percentile dihitung dari seluruh data, sistem sudah "mengintip" soal.

### 2.2 Min-Max Scaling

$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

- $x$ = nilai asli.
- $x'$ = nilai setelah scaling.
- $x_{\min}, x_{\max}$ = nilai minimum dan maksimum **pada train**.
- Penurunan:
  - geser supaya titik terendah menjadi 0: $x - x_{\min}$.
  - bagi dengan lebar rentang supaya titik tertinggi menjadi 1.
- Kenapa outlier berbahaya:
  - satu lagu `-60` dB memaksa $x_{\min} = -60$.
  - akibatnya sebagian besar lagu normal berdesakan di rentang sempit (abstraksi mencatat `[0.73, 0.83]`).
  - solusi: *winsorization* -> nilai di bawah $P_1$ (percentile ke-1) dinaikkan menjadi $P_1$, barisnya tidak dibuang.
- Catatan implementasi: nilai test bisa keluar dari `[0, 1]`, jadi lakukan `clip`.

## 3. Russell's Circumplex: Emosi sebagai Titik Koordinat

### 3.1 Konsepnya

- Russell menggambarkan emosi pada bidang 2D:
  - sumbu x = `valence` (tidak menyenangkan → menyenangkan).
  - sumbu y = `arousal` (tenang → bergairah).

```
                      arousal (y) tinggi
                             90°
          Q2 (tegang,        |        Q1 (happy, 45°)
          marah)             |
   180° ---------------------O(x0, y0)---------------- 0°  valence (x)
                             |
          Q3 (sad, -135°)    |        Q4 (calm, -45°)
                            -90°
```

- `energetic` diberi target **busur** $[45^\circ, 135^\circ]$, bukan satu titik.
  - rationale: lagu `energetic` bisa bernada positif (EDM euforia) maupun negatif (metal agresif). Yang sama adalah arousal-nya tinggi.

### 3.2 Kenapa Bisa Dihitung dengan Trigonometri?

- Begitu setiap lagu punya dua angka, lagu itu **sudah menjadi titik** $(x, y)$ di kertas berpetak.
- Titik pusat emosi netral adalah $(x_0, y_0)$. Ada dua pilihan:
  - theoretical: $(0.5, 0.5)$.
  - data-driven: (median `valence`, median `arousal`).
- Langkah 1, pindahkan pusat ke titik netral:

$$\Delta x = x - x_0, \qquad \Delta y = y - y_0$$

- $\Delta x, \Delta y$ = posisi lagu relatif terhadap pusat.

- Langkah 2, dari titik pusat, lagu membentuk **segitiga siku-siku**:

```
                      • lagu (x, y)
                   /  |
              r  /    |  Δy
               /      |
             / θ      |
   (x0,y0) •----------+
                Δx
```

- Langkah 3, jarak dari pusat lewat Pythagoras:

$$r = \sqrt{\Delta x^2 + \Delta y^2}$$

- $r$ = radius, yaitu seberapa jauh lagu dari netral (kekuatan emosinya).

- Langkah 4, sudut dari definisi trigonometri:

$$\cos\theta = \frac{\Delta x}{r}, \quad \sin\theta = \frac{\Delta y}{r}, \quad \tan\theta = \frac{\Delta y}{\Delta x} \;\Rightarrow\; \theta = \operatorname{atan2}(\Delta y, \Delta x)$$

- $\theta$ = sudut lagu, diukur berlawanan jarum jam dari sumbu x positif.

- Intuisi:
  - $\theta$ menjawab **jenis emosi** (arahnya ke mana).
  - $r$ menjawab **kekuatan emosi** (sejauh apa dari netral).
- Kenapa `atan2`, bukan `atan`:
  - $\arctan(\Delta y / \Delta x)$ tidak bisa membedakan $(+,+)$ dengan $(-,-)$ karena hasil baginya sama-sama positif.
  - `atan(y/x)` juga gagal saat $\Delta x = 0$.
  - `atan2` menerima $\Delta y$ dan $\Delta x$ terpisah, sehingga kuadrannya benar.

### 3.3 Selisih Sudut (Circular Distance)

- Sudut itu melingkar: $170^\circ$ dan $-170^\circ$ hanya berjarak $20^\circ$, bukan $340^\circ$.
- $\theta$ = sudut lagu, $\theta^*$ = sudut target mood.
- $\Delta\theta$ = selisih sudut terpendek, selalu di $[0^\circ, 180^\circ]$.

#### Cara berpikir natural

- Dari satu titik ke titik lain di lingkaran ada **dua jalan**, dan jumlah keduanya $360^\circ$. Ambil yang lebih pendek:

$$d = |\theta - \theta^*| \bmod 360^\circ, \qquad \Delta\theta = \min(d,\ 360^\circ - d)$$

- Contoh $\theta = 10^\circ$, $\theta^* = 350^\circ$: $d = 340^\circ$, sehingga $\Delta\theta = \min(340^\circ, 20^\circ) = 20^\circ$.

#### Rumus alternatif: geser, lipat, geser balik

$$\Delta\theta = \left| \left((\theta - \theta^* + 180^\circ) \bmod 360^\circ\right) - 180^\circ \right|$$

- Masalah: $\bmod\ 360^\circ$ hanya menghasilkan $[0^\circ, 360^\circ)$, sehingga angkanya melompat tepat di sekitar target. Dengan target $90^\circ$:

| $\theta$ | $89^\circ$ | $90^\circ$ (target) | $91^\circ$ |
|---|---|---|---|
| $(\theta - \theta^*) \bmod 360^\circ$ | $359^\circ$ | $0^\circ$ | $1^\circ$ |
| setelah geser, lipat, geser balik | $-1^\circ$ | $0^\circ$ | $1^\circ$ |

- Solusi: $+180^\circ$ memindahkan titik loncat ke **seberang target**, lalu $-180^\circ$ mengembalikan posisinya.
- Di seberang target, loncatan dari $180^\circ$ ke $-180^\circ$ tidak mengganggu, karena nilai mutlaknya sama.
- Kenapa valid: $\bmod$ hanya membuang $k$ putaran penuh, sehingga arah tidak berubah:

$$\left((\theta - \theta^* + 180^\circ) \bmod 360^\circ\right) - 180^\circ = (\theta - \theta^*) - 360^\circ k, \quad k = \left\lfloor \frac{\theta - \theta^* + 180^\circ}{360^\circ} \right\rfloor$$

- Tracing $\theta = 10^\circ$, $\theta^* = 350^\circ$: $-340 \to -160 \to 200 \to 20$, sehingga $\Delta\theta = 20^\circ$.

#### Kapan pakai yang mana

- Kedua cara menghasilkan $\Delta\theta$ yang sama.
- `min`: niatnya lebih mudah dibaca, cocok bila hanya butuh jarak.
- Geser-lipat: sebelum dimutlakkan, tandanya juga memberi tahu arah putar (hitung `target - theta` untuk arah menuju target).

```python
d = np.abs(theta - theta_target) % 360
delta = np.minimum(d, 360 - d)
```

- Kenapa nilai akhirnya memakai $\cos(\Delta\theta)$:

| $\Delta\theta$ | $\cos$ | arti |
|---|---|---|
| $0^\circ$ | $1$ | tepat sasaran |
| $45^\circ$ | $0.71$ | masih searah |
| $90^\circ$ | $0$ | tidak berhubungan |
| $180^\circ$ | $-1$ | berlawanan |

### 3.4 Representasinya di Pemrograman

- Di komputer tidak ada "kertas". Satu titik = dua angka; banyak titik = dua array.

```python
import numpy as np

x = df["valence"].to_numpy()
y = df["arousal"].to_numpy()
x0, y0 = 0.5, 0.5

dx, dy = x - x0, y - y0
r = np.hypot(dx, dy)                      # Pythagoras
theta = np.degrees(np.arctan2(dy, dx))    # (-180, 180]

def circ_dist(a, b):
    return np.abs((a - b + 180) % 360 - 180)

d_happy = circ_dist(theta, 45)
inside = (theta >= 45) & (theta <= 135)
d_energetic = np.where(inside, 0,
    np.minimum(circ_dist(theta, 45), circ_dist(theta, 135)))
```

- Hal yang perlu diingat:
  - `np.arctan2` menerima urutan `(y, x)` dan menghasilkan **radian**.
  - operasi dilakukan sekaligus pada seluruh array (*vectorized*), tanpa loop per lagu.
  - jika $r = 0$, sudut tidak bermakna (kode memberi 0), tetapi bobot $r$ membuatnya tidak berpengaruh.

## 4. Merekayasa `arousal` (RQ1)

### 4.1 Kenapa Tidak Langsung Pakai `energy`?

- `energy` adalah baseline yang kuat, tetapi "bergairah" secara manusia mungkin juga dipengaruhi kerasnya suara (`loudness`), kecepatan (`tempo`), dan irama (`danceability`).
- Prinsipnya: fusi **harus membuktikan** bahwa ia lebih baik daripada `energy` saja. Kalau tidak, pakai `energy`.

### 4.2 Kandidat Fusi dan Intuisinya

- Misal $e$ = `energy`, $l$ = `loudness` ter-normalisasi.

| Kandidat | Rumus | Intuisi | Contoh $e=0.9$, $l=0.6$, $\alpha=0.5$ |
|---|---|---|---|
| Linear | $\alpha e + (1-\alpha) l$ | "boleh saling menutupi" | $0.750$ |
| Weighted Geometric | $e^{\alpha} l^{1-\alpha}$ | "keduanya harus ada" | $0.735$ |
| L2 Norm | $\sqrt{\alpha e^2 + (1-\alpha) l^2}$ | "yang besar lebih terdengar" | $0.765$ |
| Power Interaction | $e^{\alpha} l^{\beta}$ | sinergi, eksponen bebas | $0.540$ (pakai $\alpha=\beta=1$) |

- Untuk dua nilai yang sama bobotnya selalu berlaku: geometric ≤ linear ≤ L2.
- Kenapa geometric "menghukum" ketimpangan:
  - ambil logaritma: $\ln a = \alpha \ln e + (1-\alpha)\ln l$.
  - nilai mendekati 0 punya logaritma sangat negatif, sehingga menarik hasil ke bawah.
- Kenapa Power Interaction perlu Min-Max ulang:
  - jika $\alpha + \beta > 1$, angka antara 0 dan 1 cenderung mengecil (contoh $0.8^3 = 0.512$).
  - kombinasi $\alpha=\beta=0$ menghasilkan konstanta 1, sehingga Min-Max membagi dengan nol. **Kombinasi ini harus dilewati.**
- PCA PC1:
  - mencari satu arah dengan variansi terbesar: $z = \mathbf{w}^\top (\mathbf{f} - \bar{\mathbf{f}})$.
  - $\mathbf{f}$ = vektor fitur satu lagu, $\bar{\mathbf{f}}$ = rata-ratanya pada train, $\mathbf{w}$ = arah utama.
  - tanda arah PCA itu sembarang -> kalau kelompok high-arousal malah bernilai lebih kecil, kalikan $-1$.
  - rationale: ia pembanding tanpa label; variansi terbesar belum tentu bermakna emosional.

### 4.3 Bagaimana Memilih Pemenang: 4 Pilar

Setiap pilar menjawab satu pertanyaan berbeda, dan semuanya berskala $[0,1]$.

#### Pilar 1: $M_{\text{pol}}$, apakah high dan low arousal terpisah?

$$\delta = \frac{\#(h > l) - \#(h < l)}{n_H \cdot n_L}, \qquad M_{\text{pol}} = \max(0, \delta)$$

- $\delta$ = Cliff's delta.
- $h$, $l$ = nilai arousal lagu kelompok High (`happy`, `energetic`) dan Low (`calm`, `sad`).
- $n_H, n_L$ = jumlah lagu tiap kelompok.

- Intuisi: adu semua pasangan. Seberapa sering lagu High mengalahkan lagu Low?
- Contoh: High $=\{0.9, 0.7, 0.6\}$, Low $=\{0.5, 0.65, 0.2\}$.
  - dari 9 pasangan, High menang 8 dan kalah 1.
  - $\delta = (8-1)/9 = 0.778$.
- Kenapa sama dengan $2\cdot\text{AUC}-1$:
  - $\text{AUC} = P(h>l)$ (tanpa nilai seri), sehingga $P(h<l) = 1 - \text{AUC}$.
  - $\delta = \text{AUC} - (1-\text{AUC}) = 2\,\text{AUC} - 1$.

#### Pilar 2: $M_{\text{sep}}$, apakah keempat mood terpisah?

- Semua nilai diurutkan dan diberi ranking, lalu dicek apakah ranking rata-rata tiap mood berbeda.

$$H = \frac{12}{N(N+1)} \sum_{c=1}^{k} \frac{R_c^2}{n_c} - 3(N+1), \qquad M_{\text{sep}} = \operatorname{clip}_{[0,1]}\!\left(\eta^2_H\right), \quad \eta^2_H = \frac{H - k + 1}{N - k}$$

- $H$ = statistik Kruskal-Wallis.
- $\eta^2_H$ = Kruskal-Wallis eta-squared effect size (berbeda dari $\epsilon^2_R = H/(N-1)$).
- $R_c$ = jumlah ranking pada mood $c$.
- $n_c$ = jumlah lagu pada mood $c$.
- $N$ = total lagu, $k$ = jumlah mood (4).

- Contoh: 8 lagu, tiap mood 2 lagu, terpisah sempurna.
  - jumlah ranking: $3, 7, 11, 15$.
  - $H = \frac{12}{72}(202) - 27 = 6.667$.
  - $M_{\text{sep}} = (6.667 - 3)/4 = 0.917$.
- Kenapa pakai ranking: tidak perlu asumsi data berdistribusi normal, dan tahan outlier.

#### Pilar 3: $M_{\text{geom}}$, apakah titik-titiknya mengarah ke tempat yang benar?

$$A_c = \frac{\sum_{i \in c} r_i \cos(\Delta\theta_i)}{\sum_{i \in c} r_i}$$

- $A_c$ = skor alignment mood $c$.
- $r_i$ = jarak lagu $i$ dari pusat.
- $\Delta\theta_i$ = selisih sudut lagu $i$ terhadap target.

- Kenapa dibobot $r$:
  - lagu yang dekat pusat, sudutnya sangat labil. Geser sedikit saja, sudut bisa lompat $180^\circ$.
  - bobot kecil membuat lagu seperti itu tidak mengacaukan skor.
- Contoh untuk `happy` (pusat $(0.5,0.5)$, target $45^\circ$):

| lagu (valence, arousal) | $r$ | $\theta$ | $\Delta\theta$ | $\cos$ | $r\cos$ |
|---|---|---|---|---|---|
| (0.80, 0.70) | 0.361 | 33.7° | 11.3° | 0.981 | 0.354 |
| (0.60, 0.55) | 0.112 | 26.6° | 18.4° | 0.949 | 0.106 |
| (0.30, 0.80) | 0.361 | 123.7° | 78.7° | 0.196 | 0.071 |

  - $A_{\text{happy}} = 0.530 / 0.833 = 0.637$.
- Insight untuk target titik: $r\cos(\Delta\theta)$ adalah **panjang bayangan** (proyeksi) titik ke garis target. Untuk $45^\circ$ nilainya cukup $(\Delta x + \Delta y)/\sqrt{2}$, cocok dengan baris pertama: $(0.3+0.2)/1.414 = 0.354$.

##### Koreksi Peluang (*chance correction*)

$$M_{\text{geom}} = \frac{1}{4}\sum_{c} \max\left(0, \frac{A_c - b_c}{1 - b_c}\right)$$

- $b_c$ = skor yang didapat kalau sudut lagu **acak total**.
- $A_c - b_c$ = prestasi di atas tebakan acak; $1 - b_c$ = prestasi maksimum yang mungkin di atas acak.

- Penurunan $b_c$ untuk target titik:
  - rata-rata $\cos$ pada satu putaran penuh adalah 0 -> $b = 0$.
- Penurunan $b_{\text{energetic}}$ untuk busur $[45^\circ, 135^\circ]$:
  - sudut acak tersebar merata, jadi $b = \frac{1}{2\pi}\int_0^{2\pi} \cos(\Delta\theta)\, d\theta$.
  - di dalam busur (lebar $\pi/2$): $\Delta\theta = 0$, $\cos = 1$ -> kontribusi $\pi/2$.
  - di luar busur (lebar $3\pi/2$): terbagi dua sisi simetris, masing-masing $\Delta\theta = u$ dari $0$ sampai $3\pi/4$.
  - kontribusi luar: $2\int_0^{3\pi/4} \cos u \, du = 2\sin(3\pi/4) = \sqrt{2}$.
  - hasil:

$$b_{\text{energetic}} = \frac{\pi/2 + \sqrt{2}}{2\pi} = \frac{1}{4} + \frac{\sqrt{2}}{2\pi} \approx 0.4751$$

  - $u$ = jarak sudut dari tepi busur terdekat.

- Intuisi: target busur itu gawang yang lebih lebar, jadi tebakan asal pun sering "kena". Tanpa koreksi, `energetic` tampak bagus secara palsu. Misal $A = 0.80$ -> skor sebenarnya hanya $(0.80-0.475)/0.525 = 0.619$.

#### Pilar 4: $M_{\text{cal}}$, apakah titik tengah skalanya benar di 0.5?

- Cari threshold $\tau$ yang paling baik memisahkan High vs Low (Youden):

$$\tau^* = \arg\max_{\tau}\,\big(\text{TPR}(\tau) - \text{FPR}(\tau)\big), \qquad M_{\text{cal}} = \max(0,\, 1 - 2|\tau^* - 0.5|)$$

- $\text{TPR}$ = proporsi lagu High yang benar di atas $\tau$.
- $\text{FPR}$ = proporsi lagu Low yang salah di atas $\tau$.

- Intuisi: fuzzy menganggap 0.5 sebagai "sedang". Kalau batas alami datanya 0.78, maka kata "sedang" jadi salah arti.
- Contoh: $\tau^* = 0.78$ -> $M_{\text{cal}} = 1 - 2(0.28) = 0.44$.

### 4.4 Menggabungkan Skor: Kenapa Geometric Mean?

$$S_2 = \prod_{j \in \{\text{pol, sep, geom, cal}\}} (M_j + \varepsilon)^{w_j}, \quad \sum w_j = 1$$

- $M_j$ = skor pilar, $w_j$ = bobot (default $0.25$), $\varepsilon = 10^{-6}$.

- Contoh: $M = (0.60, 0.20, 0.50, 0.44)$.
  - arithmetic mean $= 0.435$.
  - geometric mean $= (0.0264)^{1/4} \approx 0.403$.
- Intuisi: seperti rapor yang tidak mengizinkan satu nilai jeblok ditutupi nilai lain (*non-compensatory*, sebagian).
- $\varepsilon$ mencegah hasil persis 0, sehingga kandidat lemah masih bisa dibandingkan.

### 4.5 Kenapa Dua Tahap?

- Ada dua pertanyaan yang tidak boleh tercampur:
  - Stage 1: "fitur mana yang **membawa sinyal**?"
  - Stage 2: "apakah **skalanya** pas untuk fuzzy?"
- Stage 1:

$$S_1 = \left[(M_{\text{pol}}+\varepsilon)(M_{\text{sep}}+\varepsilon)(M_{\text{geom,data}}+\varepsilon)\right]^{1/3}$$

- $M_{\text{geom,data}}$ = $M_{\text{geom}}$ dengan pusat median.

- Stage 2, kalibrasi pemenang:

$$a_{\text{cal}} = a^{\kappa}, \qquad \kappa = \frac{\ln 0.5}{\ln \tau^*_{\text{train}}}$$

- $a$ = arousal pemenang Stage 1, $\kappa$ = eksponen kalibrasi.

- Penurunan $\kappa$:
  - syaratnya: threshold lama harus jatuh di 0.5, yaitu $(\tau^*)^{\kappa} = 0.5$.
  - ambil $\ln$ kedua sisi: $\kappa \ln\tau^* = \ln 0.5$.
  - bagi dengan $\ln\tau^*$.
- Contoh: $\tau^* = 0.78$ -> $\kappa = (-0.693)/(-0.248) \approx 2.79$.
- Kenapa $M_{\text{pol}}$ dan $M_{\text{sep}}$ tidak berubah:
  - $a^{\kappa}$ (dengan $\kappa > 0$) selalu naik, jadi urutan lagu tetap sama.
  - kedua metrik hanya melihat urutan (ranking).
  - $M_{\text{geom}}$ **berubah**, karena sudut bergantung pada nilai, bukan urutan.

## 5. Fuzzy Inference System (RQ2)

### 5.1 Intuisi Fuzzy

- Logika biasa: `valence = 0.51` disebut tinggi, `0.49` disebut rendah. Terasa janggal.
- Logika fuzzy: satu nilai boleh "sedikit medium **dan** sedikit high".
- $\mu(x) \in [0,1]$ = derajat keanggotaan. Ini **bukan** probabilitas; ia menjawab "seberapa cocok kata ini".
- Alur: fuzzification -> evaluasi rule -> agregasi -> defuzzification.

### 5.2 Kenapa Dua Engine?

- Satu FIS dengan 7 input × 3 label = $3^7 = 2187$ kombinasi rule. Tidak mungkin diaudit manusia.
- Dipecah: $3^4 + 3^3 = 81 + 27 = 108$ kombinasi.
- Alasan makna: emosi dan warna bunyi adalah dua hal berbeda. User boleh meminta "`calm` tapi synthetic".

### 5.3 Membership Function

- Bentuk dasar segitiga (`trimf`) dengan titik $[a,b,c]$:

$$\mu(x) = \max\left(0, \min\left(\frac{x-a}{b-a}, \frac{c-x}{c-b}\right)\right)$$

- $a$ = kaki kiri, $b$ = puncak, $c$ = kaki kanan.

- Penurunan: dua garis lurus.
  - sisi naik melewati $(a,0)$ dan $(b,1)$ -> gradien $1/(b-a)$.
  - sisi turun melewati $(b,1)$ dan $(c,0)$.
  - `min` memilih garis yang berlaku, `max` memotong nilai negatif.
- Trapesium (`trapmf`) sama, hanya puncaknya berupa dataran.

```
 μ
 1 |‾‾‾‾\      /\      /‾‾‾‾   low, medium, high
   |     \    /  \    /
   |      \  /    \  /
   |       \/      \/
   |       /\      /\
 0 +------/--\----/--\------→ x
   0    p25    p50    p75   1
```

- Kenapa percentile: batas "rendah/tinggi" mengikuti sebaran data nyata, bukan tebakan.
- Ruspini partition:

$$\mu_{\text{low}}(x) + \mu_{\text{med}}(x) + \mu_{\text{high}}(x) = 1$$

- Bukti pada rentang $[p_{25}, p_{50}]$:
  - $\mu_{\text{low}} = \frac{p_{50}-x}{p_{50}-p_{25}}$ dan $\mu_{\text{med}} = \frac{x-p_{25}}{p_{50}-p_{25}}$.
  - jumlahnya $\frac{p_{50}-p_{25}}{p_{50}-p_{25}} = 1$.
- Intuisi: ketika satu label memudar, label sebelahnya menguat sebesar yang sama.
- Kenapa memilih hibrida `trapmf`–`trimf`–`trapmf` (bukan `trimf` semua atau Gaussian):
  - ujung `low` dan `high` berbentuk trapesium karena di musik ada wilayah ekstrem yang sama-sama penuh (*plateau*, misal `valence` 0.05 dan 0.15 sama-sama jelas rendah). Segitiga di ujung hanya memberi nilai 1 pada satu titik batas saja.
  - tengah `medium` berbentuk segitiga agar punya satu puncak jelas di $p_{50}$ sekaligus berbagi kaki persis dengan bahu `low` ($p_{25}$) dan `high` ($p_{75}$).
  - dibanding Gaussian (`gaussmf`) atau Generalized Bell:
    - kurva *piecewise-linear* memenuhi Ruspini ($\sum\mu = 1$) **secara eksak**; tiga kurva Gaussian tidak pernah berjumlah tepat 1 di seluruh $[0, 1]$.
    - tidak punya ekor tak nol hingga tak hingga (pada Gaussian, lagu sangat sedih pun masih sedikit menyalakan `high`).
    - parameter titik sudut langsung bermakna (kuartil data atau ambang Spotify), bukan lebar $\sigma$ yang abstrak, dan komputasinya jauh lebih murah (tanpa eksponensial) untuk ~278k lagu.
    - *trade-off*: Gaussian unggul bila ingin optimasi gradien seperti ANFIS karena turunannya mulus, tetapi proyek ini memprioritaskan sistem berbasis aturan yang transparan tanpa *backpropagation*.
- Kenapa `3` istilah linguistik (`low`, `medium`, `high`) per input, bukan `5`:
  - menjaga ukuran rule tetap manusiawi: pada Mood Engine $3^4 = 81$ kombinasi maksimum vs $5^4 = 625$; pada Texture Engine $3^3 = 27$ aturan lengkap vs $5^3 = 125$.
  - secara psikologi Russell, 3 level sudah cukup menangkap dua kutub (`low` vs `high`) ditambah zona transisi/netral (`medium`) di sekitar garis batas kuadran.

### 5.4 Mood Profiling FIS, Dihitung Manual

- Input: `valence`, `arousal`, `acousticness`, `danceability`.
- Kenapa empat:
  - `valence` + `arousal` = peta Russell.
  - `acousticness` = membedakan `calm` vs `sad`.
  - `danceability` = membedakan `happy` vs `energetic`.
- Operator:
  - `AND` = `min` -> rantai sekuat mata rantai terlemahnya.
  - agregasi = `max` -> ambil bukti terkuat.

**Fuzzification.** Misal $p_{25}=0.25$, $p_{50}=0.5$, $p_{75}=0.75$, `valence` $=0.65$, `arousal` $=0.70$.

| | low | medium | high |
|---|---|---|---|
| `valence` 0.65 | 0 | 0.4 | 0.6 |
| `arousal` 0.70 | 0 | 0.2 | 0.8 |

**Evaluasi rule** untuk channel `happy` (dua rule terakhir adalah contoh tambahan untuk melengkapi tabel):

| IF | THEN `happy` | kekuatan |
|---|---|---|
| valence high AND arousal high | high | $\min(0.6, 0.8) = 0.6$ |
| valence medium AND arousal high | medium | $\min(0.4, 0.8) = 0.4$ |
| valence high AND arousal medium | medium | $\min(0.6, 0.2) = 0.2$ |

- Agregasi: `high` $= 0.6$, `medium` $= \max(0.4, 0.2) = 0.4$.

**Defuzzification Sugeno** (weighted average):

$$\mu_c = \frac{\sum_j \alpha_j z_j}{\sum_j \alpha_j}$$

- $\alpha_j$ = kekuatan output label $j$, $z_j$ = nilai singleton (`0.15`, `0.50`, `0.85`).

- $\mu_{\text{happy}} = \frac{0.6(0.85) + 0.4(0.50)}{0.6+0.4} = 0.71$.

**Defuzzification Mamdani** (centroid):

$$\mu_c = \frac{\int z\, \mu_{\text{agg}}(z)\, dz}{\int \mu_{\text{agg}}(z)\, dz}$$

- $z$ = sumbu output, $\mu_{\text{agg}}$ = bentuk gabungan semua himpunan output yang sudah dipotong.

- Intuisi: potong tiap himpunan output setinggi kekuatan rule, gabungkan, lalu cari **titik seimbang** bentuk tersebut (seperti mencari titik tumpu potongan karton).
- Hitungannya untuk `medium` dipotong 0.4 dan `high` dipotong 0.6:

| potongan | rentang $z$ | luas | titik berat | luas × titik berat |
|---|---|---|---|---|
| segitiga naik | 0.25–0.35 | 0.020 | 0.317 | 0.0063 |
| dataran 0.4 | 0.35–0.65 | 0.120 | 0.500 | 0.0600 |
| trapesium naik | 0.65–0.70 | 0.025 | 0.677 | 0.0169 |
| dataran 0.6 | 0.70–1.00 | 0.180 | 0.850 | 0.1530 |
| total | | 0.345 | | 0.2363 |

- $\mu_{\text{happy}} = 0.2363 / 0.345 \approx 0.685$.
- Bandingkan: Mamdani `0.685` vs Sugeno `0.71`. Mirip, tetapi Sugeno jauh lebih murah karena tidak perlu integral.
- Kenapa **kedua** engine (Mood dan Texture) menjalankan Mamdani **dan** Zero-Order Sugeno, bukan jenis FIS lain:
  - tujuan riset (RQ2): melakukan benchmark terkontrol pada rule base yang identik untuk mengukur *trade-off* ekspresivitas vs kecepatan pada ~278k lagu (celah yang belum dijawab studi terdahulu).
  - kenapa tidak memakai First-Order Sugeno ($z = p_1 x_1 + \dots + r$): memiliki banyak koefisien linear per rule yang umumnya harus dilatih secara *neuro-fuzzy* (ANFIS), sehingga mengurangi kemudahan audit manusia.
  - kenapa tidak memakai Tsukamoto: mensyaratkan MF output selalu monotonik, sehingga kurang natural untuk istilah tengah yang simetris seperti `medium` atau `hybrid`.
  - panduan pemilihan untuk deployment akhir (katalog *offline* Streamlit):
    - Texture Engine: Mamdani dan Sugeno nyaris identik ($\rho \approx 0.995$), sehingga **Zero-Order Sugeno** paling efisien tanpa kompromi kualitas.
    - Mood Engine: jika katalog *offline* statis (~278k lagu sekali hitung dalam beberapa detik), **Mamdani** tetap layak untuk memaksimalkan separabilitas; jika butuh *re-indexing* cepat atau skala jutaan lagu, **Zero-Order Sugeno** jauh lebih unggul secara komputasi.

### 5.5 Hal Penting Saat Menyusun Rule

- Mood Engine disusun dalam **3 lapis** (`56` rule terkurasi: `10` happy, `12` energetic, `14` calm, `20` sad — tetap jauh lebih ringkas dari tabel penuh $81 \times 4 = 324$ atau monolitik $3^7 = 2.187$):
  - Tier 1: aturan inti kuadran Russell + *suppression anchors* (`low`).
  - Tier 2: disambiguasi empiris berbasis `acousticness` & `danceability` (`calm` vs `sad`, `happy` vs `energetic`).
  - Tier 3: penutup zona transisi/netral (`medium`), sehingga tidak ada kombinasi input yang bolong.
- Mengapa setiap channel mood **wajib** punya rule berkonsekuen `low`, `medium`, dan `high`:
  - jika hanya ada rule berkonsekuen `high`, Sugeno akan **selalu** menghasilkan `0.85` setiap kali ada rule yang menyala.
  - jika tidak ada rule yang menyala, penyebut menjadi 0 (error).
- Verifikasi otomatis **81/81**: karena keempat input memenuhi partisi Ruspini ($\max_t \mu_t(x) \ge 0.5$), lolos audit `81/81` cakupan + `0` konflik (`high` dan `low` menyala bersamaan) + `0` *soft overlap* secara matematis menjamin **nol *dead zone*** dan **nol *fallback*** di seluruh $[0, 1]^4$.
- Metode agregasi Sugeno dikunci pada **`max` per label output** (`low`, `medium`, `high`) sebelum rata-rata berbobot terhadap 3 singleton, agar konsisten dengan agregasi Mamdani. Pada contoh 5.4, `max` per label memberi `0.71` (berbeda dengan penjumlahan per rule yang memberi `0.65`).

### 5.6 Output: Vektor Mood 4D

$$\mathbf{v}_{\text{mood}} = [\mu_{\text{happy}}, \mu_{\text{energetic}}, \mu_{\text{calm}}, \mu_{\text{sad}}]$$

- Jumlahnya **tidak harus 1**, karena tiap channel dihitung sendiri.
- Rationale: lagu bittersweet bisa `sad` dan `calm` sekaligus. Satu label akan membuang informasi itu.
- Dengan MF output di abstraksi, rentang praktisnya sekitar `[0.17, 0.83]` (Mamdani) dan `[0.15, 0.85]` (Sugeno), bukan `[0, 1]` penuh.
- Kenapa output Mood cukup `3` level (`0.15`, `0.50`, `0.85`): nuansa halus sudah terbentuk dari kombinasi 4 dimensi paralel. Nilai ujung diletakkan di `0.15` dan `0.85` (bukan `0.0` dan `1.0`) agar sejalan dengan rentang centroid Mamdani (`~0.17–0.83`) sekaligus mencegah terbentuknya vektor mood nol total.

### 5.7 Texture Music Index FIS

- Input: `acousticness`, `instrumentalness`, `liveness`.
- Output: $T \in [0,1]$; 0 = organic, 1 = synthetic.
- 27 rule -> 5 level (`very_organic` sampai `very_synthetic`: singleton `0.10`, `0.30`, `0.50`, `0.70`, `0.90`).
  - kenapa output Texture pakai `5` level (lebih rapat dari `3` level pada Mood): karena seluruh spektrum organik-ke-sintetik dipadatkan ke **satu** angka skalar $T$, sehingga dibutuhkan resolusi lebih halus agar 27 rule bisa membedakan misalnya vokal akustik (`organic = 0.30`) dari akustik instrumental *live* (`very_organic = 0.10`).
- Contoh: `acousticness` tinggi dan `instrumentalness` tinggi (piano solo) -> `very_organic` -> $T \approx 0.10$.
- Kenapa MF `instrumentalness` dan `liveness` tidak pakai percentile murni:
  - $p_{25} = 0.000$ dan $p_{50} = 0.001$ pada `instrumentalness` -> segitiga akan gepeng di dekat nol.
  - maka dipakai anchor berbasis makna fitur Spotify dengan titik sudut saling berbagi agar **tetap memenuhi partisi Ruspini ($\sum \mu = 1$)** seperti Mood Engine:

| fitur | low | medium | high |
|---|---|---|---|
| `instrumentalness` | [0, 0, 0.05, 0.35] | [0.05, 0.35, 0.75] | [0.35, 0.75, 1, 1] |
| `liveness` | [0, 0, 0.12, 0.30] | [0.12, 0.30, 0.70] | [0.30, 0.70, 1, 1] |

### 5.8 Mengevaluasi FIS

- Label `mood` **tidak pernah** menjadi input inference; ia hanya kunci jawaban.
  - catatan: label train tetap dipakai saat memilih `arousal` dan menyusun rule disambiguasi. Jadi sebut sistem ini *label-informed* pada tahap desain.
- Pertanyaan dan metriknya:
  - apakah channel terpisah? -> Kruskal-Wallis, Dunn's test.
  - apakah mood teratas benar? -> Balanced Accuracy, Macro F1, top-2 hit rate, OvR ROC-AUC.
  - apakah besar angkanya masuk akal? -> Brier score, log-loss (normalisasi vektor dulu supaya berjumlah 1).
  - apakah Sugeno setia pada Mamdani? -> Spearman, Pearson, MAD, waktu, memori.
  - apakah tekstur independen dari mood? -> korelasi $T$ dengan $\mathbf{v}_{\text{mood}}$.

## 6. Recommender System (RQ3)

### 6.1 Cosine Similarity: Trigonometri di 4 Dimensi

- Kita ingin tahu: apakah **komposisi** mood user searah dengan komposisi mood lagu?
- Penurunan dari aturan cosinus pada segitiga dengan sisi $\mathbf{m}$, $\mathbf{v}$, dan $\mathbf{m}-\mathbf{v}$:

$$\|\mathbf{m}-\mathbf{v}\|^2 = \|\mathbf{m}\|^2 + \|\mathbf{v}\|^2 - 2\|\mathbf{m}\|\|\mathbf{v}\|\cos\phi$$

- sisi kiri juga bisa diuraikan secara aljabar:

$$\|\mathbf{m}-\mathbf{v}\|^2 = \sum_k (m_k - v_k)^2 = \|\mathbf{m}\|^2 + \|\mathbf{v}\|^2 - 2\,\mathbf{m}\cdot\mathbf{v}$$

- samakan keduanya:

$$\cos\phi = \frac{\mathbf{m}\cdot\mathbf{v}}{\|\mathbf{m}\|\,\|\mathbf{v}\|}$$

- $\mathbf{m}$ = vektor mood user, $\mathbf{v}$ = vektor mood lagu.
- $\phi$ = sudut di antara keduanya.
- $\|\cdot\|$ = panjang vektor (Pythagoras yang diperluas), $\mathbf{m}\cdot\mathbf{v} = \sum_k m_k v_k$.

- Kenapa tetap berlaku di 4D: dua vektor, berapa pun dimensinya, selalu terletak pada satu bidang datar. Di bidang itulah segitiga kertas tadi digambar.
- Karena semua komponen tidak negatif, nilainya berada di $[0,1]$.
- Contoh: $\mathbf{m} = [0.8, 0.4, 0, 0]$, $\mathbf{v} = [0.71, 0.60, 0.17, 0.17]$.
  - dot $= 0.568 + 0.240 = 0.808$.
  - $\|\mathbf{m}\| = 0.894$, $\|\mathbf{v}\| = 0.960$.
  - $\cos\phi = 0.808 / 0.859 = 0.941$.
- Trade-off:
  - kelebihan: slider `[0.4, 0.2]` dan `[0.8, 0.4]` dianggap sama (rasionya sama).
  - kekurangan: **intensitas diabaikan**. Karena itu ada ablation melawan Euclidean distance.

### 6.2 Static Mode

$$\text{Score}(i) = \gamma \cos(\mathbf{m}_{\text{user}}, \mathbf{v}_i) + (1-\gamma)\left(1 - |T_{\text{pref}} - T_i|\right)$$

- $\gamma$ = bobot mood (default $0.75$).
- $\mathbf{v}_i$, $T_i$ = vektor mood dan tekstur lagu $i$.
- $T_{\text{pref}}$ = preferensi tekstur user.

- Intuisi: $|T_{\text{pref}} - T_i|$ adalah jarak; $1 - \text{jarak}$ mengubahnya menjadi kemiripan.
- Contoh: $\cos = 0.941$, $T_{\text{pref}} = 0.2$, $T_i = 0.35$.
  - $\text{Score} = 0.75(0.941) + 0.25(0.85) = 0.918$.
- Tanpa preferensi tekstur, skor cukup cosine.
- Catatan: bobot $0.75$ belum tentu berarti pengaruh 75%. Jika cosine antar lagu nyaris sama sementara tekstur sangat bervariasi, tekstur bisa lebih menentukan ranking. Inilah gunanya sweep $\gamma$.

### 6.3 Transition Mode: Iso-Principle

- Konsep dari terapi musik: mulai dari musik yang **cocok dengan perasaan sekarang**, lalu geser perlahan menuju perasaan tujuan.
- rationale: user yang sedih lalu langsung diberi lagu pesta akan merasa tidak dipahami.
- Waypoint:

$$\mathbf{m}^{(t)} = (1-\lambda_t)\,\mathbf{m}_{\text{start}} + \lambda_t\,\mathbf{m}_{\text{target}}, \qquad t = 0, \dots, N-1$$

- $\lambda_t$ = progres transisi (0 sampai 1), $N$ = panjang playlist (minimal 2).

- Penurunan: titik di garis lurus = titik awal + sebagian perjalanan.
  - $\mathbf{m}^{(t)} = \mathbf{m}_{\text{start}} + \lambda_t(\mathbf{m}_{\text{target}} - \mathbf{m}_{\text{start}})$, lalu dikelompokkan ulang.
- Dua gaya langkah:
  - linear: $\lambda_t = \frac{t}{N-1}$ -> langkah sama besar.
  - cosine easing: $\lambda_t = \frac{1-\cos(\pi t/(N-1))}{2}$ -> pelan di awal dan akhir. Cosine bergerak dari $1$ ke $-1$, lalu dibalik dan dipetakan ke $[0,1]$.
- Contoh $N=5$, start $[0,0,0.2,0.8]$, target $[0.8,0.2,0,0]$:

| $t$ | $\lambda$ linear | $\mathbf{m}^{(t)}$ | $\lambda$ cosine |
|---|---|---|---|
| 0 | 0.00 | [0.0, 0.00, 0.20, 0.8] | 0.000 |
| 1 | 0.25 | [0.2, 0.05, 0.15, 0.6] | 0.146 |
| 2 | 0.50 | [0.4, 0.10, 0.10, 0.4] | 0.500 |
| 3 | 0.75 | [0.6, 0.15, 0.05, 0.2] | 0.854 |
| 4 | 1.00 | [0.8, 0.20, 0.00, 0.0] | 1.000 |

- Pemilihan lagu per langkah:

$$\text{Score}(i,t) = \gamma\cos(\mathbf{m}^{(t)}, \mathbf{v}_i) + (1-\gamma)(1 - |T^{(t)} - T_i|) - \eta\,\mathbf{1}_{t>0}\,\|\mathbf{v}_i - \mathbf{v}_{i_{t-1}}\|_2$$

- $\eta$ = bobot penalti lompatan.
- $\mathbf{1}_{t>0}$ = 1 jika bukan lagu pertama.
- $\mathbf{v}_{i_{t-1}}$ = lagu sebelumnya.
- $T^{(t)}$ = tekstur target pada langkah $t$ (tetap, atau diinterpolasi seperti mood).

- Kenapa *greedy* dan tanpa duplikat: cepat dan cukup untuk interaktif. Kekurangannya, hasil belum tentu optimal untuk playlist secara keseluruhan.
- Guard: tolak $\mathbf{m}_{\text{start}}$ **dan** $\mathbf{m}_{\text{target}}$ yang nol semua, karena cosine membagi dengan panjang vektor.

### 6.4 Metrik Evaluasi Offline

- Static:
  - top-K mean cosine -> seberapa dekat hasil dengan permintaan.
  - Precision@K, NDCG@K -> apakah label mood benar, dan yang benar ada di posisi atas.
  - $\text{MAE}_T = \frac{1}{K}\sum |T_{\text{pref}} - T_i|$ -> ketepatan tekstur.
  - Intra-List Diversity -> apakah daftar terlalu seragam.
  - catalog coverage -> apakah hanya lagu itu-itu saja yang muncul.
- Transition:

$$\text{TAE} = \frac{1}{N}\sum_{t=0}^{N-1}\left[1 - \cos(\mathbf{m}^{(t)}, \mathbf{v}_t)\right], \qquad \text{TS} = \frac{1}{N-1}\sum_{t=1}^{N-1}\|\mathbf{v}_t - \mathbf{v}_{t-1}\|_2$$

- $\mathbf{v}_t$ = vektor mood lagu terpilih pada langkah $t$.
- $\text{TAE}$ = penyimpangan dari rute; $\text{TS}$ = rata-rata besar lompatan. Keduanya makin kecil makin baik.
- Directional Monotonicity = Spearman antara $t$ dan kemiripan ke target; mendekati 1 berarti konsisten mendekat.
- Batas klaim: metrik ini membuktikan playlist **mengikuti rute**, bukan membuktikan user benar-benar merasa lebih baik. Klaim terakhir butuh user study.

## 7. System Design

### 7.1 Offline vs Online

```mermaid
flowchart TD
  subgraph Offline_Notebook
    A[data/raw CSV mentah] --> B[Split 80/20 dan preprocessing]
    B --> P[(data/processed: train & test CSV)]
    B --> C[Scaler dan arousal]
    C --> D[Dua FIS]
    D --> E[(artifacts/fis: catalog & fis_config.json)]
    C --> F[(artifacts/scalers: pkl & metadata.json)]
    D --> K[(artifacts/evaluation: tables, figures, JSON)]
  end
  subgraph Online_Streamlit
    G[Slider] --> H[Vectorized scoring]
    E --> H
    H --> I[Top-N atau Iso playlist]
    I --> J[Player Spotify]
  end
```

- Rationale:
  - profil lagu tidak berubah antar user -> cukup dihitung **sekali** lalu disimpan ke `artifacts/fis/` bersama scaler di `artifacts/scalers/`.
  - 278 ribu × 4 angka `float32` hanya sekitar 4.5 MB.
  - aplikasi tidak perlu menjalankan FIS saat user menggeser slider.

### 7.2 Retrieval Vectorized

```python
V = catalog[MOODS].to_numpy(np.float32)            # (n_lagu, 4)
V_unit = V / np.linalg.norm(V, axis=1, keepdims=True)

def recommend(m, T_pref=None, gamma=0.75, n=10):
    score = V_unit @ (m / np.linalg.norm(m))       # cosine semua lagu
    if T_pref is not None:
        score = gamma * score + (1 - gamma) * (1 - np.abs(T_pref - T))
    top = np.argpartition(-score, n)[:n]
    return top[np.argsort(-score[top])]
```

- $T$ pada kode = array tekstur seluruh katalog.
- Menormalkan vektor lebih dulu membuat cosine tinggal satu perkalian matriks.
- Vector database belum diperlukan pada skala ini.

### 7.3 Ringkasan Keputusan

| Keputusan | Alternatif | Alasan | Harga yang dibayar |
|---|---|---|---|
| FIS | neural network | bisa dijelaskan, ringan | rule perlu dirancang manual |
| dua engine | satu FIS 7 input | hindari rule explosion | interaksi mood-tekstur tidak dimodelkan |
| content-based | collaborative filtering | tidak ada data interaksi | personalisasi terbatas pada slider |
| vektor 4D | satu kelas | mood bisa campur | skoring sedikit lebih rumit |
| Mamdani **dan** Sugeno | salah satu | benchmark fidelity vs kecepatan | implementasi dua kali |
| pre-compute | inference real-time | latency rendah | katalog harus dibangun ulang bila rule berubah |
| NumPy vectorized | `scikit-fuzzy` per lagu | cepat untuk 278k | kode ditulis sendiri, harus divalidasi |
| simpan scaler `.pkl` | fit ulang di app | transformasi identik | versi artefak harus dijaga |

- Tips Mamdani batch: diskretisasi 101 titik berarti sekitar 28 juta nilai per channel, jadi proses per *chunk* agar RAM aman.

## 8. Ablation dan Kontribusi

- Ablation = copot atau ganti satu komponen, lalu lihat apakah hasilnya memburuk.

| Ablation | Pertanyaan | Yang dibandingkan |
|---|---|---|
| 1 `arousal` | apakah fusi layak? | single, pairwise, PCA; bobot skor; winsorization |
| 2 FIS | desain fuzzy mana terbaik? | Mamdani/Sugeno, jenis MF, 2 vs 4 input, `min` vs `prod` |
| 3 recommender | apakah tekstur dan Iso berguna? | sweep $\gamma$, cosine vs Euclidean, linear vs easing vs abrupt, $\eta$ |
| 4 cost | layak dipakai? | waktu pre-compute, latency query, RAM |

- Kontribusi yang diklaim:
  - protokol seleksi `arousal` yang objektif.
  - dual-engine data-driven FIS.
  - benchmark Mamdani vs Sugeno skala besar.
  - generator playlist Iso-Principle di ruang vektor fuzzy.

## 9. Rangkuman Satu Cerita

Sebuah lagu masuk sebagai deretan fitur audio. Fitur itu dibersihkan dan diskalakan memakai aturan dari data train. Energinya diringkas menjadi `arousal`, yang dipilih karena terbukti memisahkan mood dan mengarah benar pada lingkaran Russell. Engine pertama menerjemahkan lagu menjadi empat derajat mood, engine kedua menjadi satu angka tekstur. Ketika user menggeser slider, sistem mencari lagu yang vektornya paling searah. Jika user ingin berpindah perasaan, sistem berjalan setapak demi setapak dari titik awal ke titik tujuan.