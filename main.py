"""
Sistem Kontrol Suhu Ruang Produksi Berbasis Fuzzy Logic (Mamdani)
Case Method - Mata Kuliah Kecerdasan Buatan (3TIK40038)
Perusahaan studi kasus : PT Otomasi Tani Sejahtera (manufaktur elektronik)

Input  : suhu_area_rakit (18-42 °C), rh_area_rakit (25-95 %RH)
Output : daya_ac (0-100 %)
Metode : Mamdani, defuzzifikasi centroid
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib
import os, sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def tampilkan():
    """Tampilkan grafik di jendela (jika ada layar), lalu tutup."""
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


print("=" * 52)
print("PT OTOMASI TANI SEJAHTERA")
print("SISTEM KONTROL SUHU RUANG PRODUKSI - FUZZY MAMDANI")
print("=" * 52)

# ---------------------------------------------------------------
# LANGKAH 1: VARIABEL FUZZY
# ---------------------------------------------------------------
suhu_area_rakit = ctrl.Antecedent(np.arange(18, 42.5, 0.5), 'suhu_area_rakit')
rh_area_rakit  = ctrl.Antecedent(np.arange(25, 95.5, 0.5), 'rh_area_rakit')
daya_ac      = ctrl.Consequent(np.arange(0, 100.5, 0.5), 'daya_ac')  # centroid (default)

# ---------------------------------------------------------------
# LANGKAH 2: FUNGSI KEANGGOTAAN
# ---------------------------------------------------------------
# Suhu ruang produksi (4 himpunan)
suhu_area_rakit['dingin'] = fuzz.trapmf(suhu_area_rakit.universe, [18, 18, 20.5, 23.5])
suhu_area_rakit['nyaman'] = fuzz.trimf(suhu_area_rakit.universe, [22, 24.5, 27])
suhu_area_rakit['hangat'] = fuzz.trimf(suhu_area_rakit.universe, [25.5, 28.5, 32])
suhu_area_rakit['panas']  = fuzz.trapmf(suhu_area_rakit.universe, [30.5, 34, 42, 42])

# Kelembaban relatif (3 himpunan)
rh_area_rakit['kering'] = fuzz.trapmf(rh_area_rakit.universe, [25, 25, 34, 48])
rh_area_rakit['ideal']  = fuzz.trimf(rh_area_rakit.universe, [40, 54, 68])
rh_area_rakit['lembab'] = fuzz.trapmf(rh_area_rakit.universe, [60, 73, 95, 95])

# Daya pendingin (4 himpunan)
daya_ac['minimum'] = fuzz.trapmf(daya_ac.universe, [0, 0, 7, 20])
daya_ac['rendah']  = fuzz.trimf(daya_ac.universe, [12, 27, 42])
daya_ac['sedang']  = fuzz.trimf(daya_ac.universe, [35, 52, 69])
daya_ac['tinggi']  = fuzz.trapmf(daya_ac.universe, [58, 76, 92, 100])
print("Variabel dan fungsi keanggotaan berhasil dibuat!")

# ---------------------------------------------------------------
# LANGKAH 3: ATURAN FUZZY (4 x 3 = 12 aturan)
# ---------------------------------------------------------------
S, K, D = suhu_area_rakit, rh_area_rakit, daya_ac
rules = [
    ctrl.Rule(S['dingin'] & K['kering'], D['minimum']),   # R1
    ctrl.Rule(S['dingin'] & K['ideal'],  D['minimum']),   # R2
    ctrl.Rule(S['dingin'] & K['lembab'], D['rendah']),    # R3
    ctrl.Rule(S['nyaman'] & K['kering'], D['minimum']),   # R4
    ctrl.Rule(S['nyaman'] & K['ideal'],  D['rendah']),    # R5
    ctrl.Rule(S['nyaman'] & K['lembab'], D['sedang']),    # R6
    ctrl.Rule(S['hangat'] & K['kering'], D['rendah']),    # R7
    ctrl.Rule(S['hangat'] & K['ideal'],  D['sedang']),    # R8
    ctrl.Rule(S['hangat'] & K['lembab'], D['tinggi']),    # R9
    ctrl.Rule(S['panas']  & K['kering'], D['sedang']),    # R10
    ctrl.Rule(S['panas']  & K['ideal'],  D['tinggi']),    # R11
    ctrl.Rule(S['panas']  & K['lembab'], D['tinggi']),    # R12
]
print(f"{len(rules)} aturan fuzzy berhasil dibuat!")

# ---------------------------------------------------------------
# LANGKAH 4: SISTEM INFERENSI MAMDANI
# ---------------------------------------------------------------
sistem_kendali_ac = ctrl.ControlSystem(rules)
print("Sistem Inferensi Fuzzy Mamdani berhasil dibuat!")

# ---------------------------------------------------------------
# LANGKAH 5: PENGUJIAN
# ---------------------------------------------------------------
data_pengujian = [
    (19.5, 38),   # dingin, agak kering
    (24.5, 54),   # kondisi ideal
    (26.0, 66),   # nyaman menuju hangat, mulai lembab
    (28.5, 47),   # hangat, kelembaban batas kering-ideal
    (31.0, 36),   # hangat menuju panas, kering
    (35.5, 71),   # panas, hampir lembab penuh
    (41.0, 93),   # panas ekstrem dan sangat lembab
]
hasil_pengujian = []
print("\n" + "=" * 52)
print("HASIL PENGUJIAN SISTEM FUZZY")
print("=" * 52)
for no, (suhu_in, rh_in) in enumerate(data_pengujian, start=1):
    sim = ctrl.ControlSystemSimulation(sistem_kendali_ac)
    sim.input['suhu_area_rakit'] = suhu_in
    sim.input['rh_area_rakit'] = rh_in
    sim.compute()
    daya = sim.output['daya_ac']
    hasil_pengujian.append((no, suhu_in, rh_in, daya))
    print(f"\nPengujian ke-{no}")
    print(f"Suhu area rakit     : {suhu_in} °C")
    print(f"Kelembaban (RH)     : {rh_in} %RH")
    print(f"Daya AC             : {daya:.2f} %")
print("\n" + "=" * 52)
print("SELURUH PENGUJIAN SELESAI")
print("=" * 52)

# ---------------------------------------------------------------
# LANGKAH 6: VISUALISASI
# ---------------------------------------------------------------
# a) Fungsi keanggotaan
fig, axes = plt.subplots(3, 1, figsize=(9, 10))
for var, ax, judul in [(S, axes[0], "Suhu Area Rakit (°C)"),
                       (K, axes[1], "Kelembaban Area Rakit (%RH)"),
                       (D, axes[2], "Daya AC (%)")]:
    for term in var.terms:
        ax.plot(var.universe, var[term].mf, linewidth=2, label=term)
    ax.set_title(f"Fungsi Keanggotaan {judul}")
    ax.set_ylabel("Derajat keanggotaan")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("grafik_fungsi_keanggotaan.png", dpi=130)
tampilkan()

# b) Grafik batang hasil pengujian
labels = [f"Uji {d[0]}\n{d[1]}°C, {d[2]}%" for d in hasil_pengujian]
nilai = [d[3] for d in hasil_pengujian]
plt.figure(figsize=(10, 5.5))
bars = plt.bar(labels, nilai, width=0.55, color="#2E75B6")
for b, n in zip(bars, nilai):
    plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{n:.2f}%", ha="center")
plt.title("Hasil Pengujian Sistem Kontrol Suhu Fuzzy Mamdani")
plt.xlabel("Data pengujian (suhu, kelembaban)")
plt.ylabel("Daya AC (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("grafik_hasil_pengujian.png", dpi=130)
tampilkan()

# c) Permukaan kontrol 3D
sim = ctrl.ControlSystemSimulation(sistem_kendali_ac)
xs = np.linspace(18, 42, 25)
ys = np.linspace(25, 95, 25)
X, Y = np.meshgrid(xs, ys)
Z = np.zeros_like(X)
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        sim.input['suhu_area_rakit'] = X[i, j]
        sim.input['rh_area_rakit'] = Y[i, j]
        sim.compute()
        Z[i, j] = sim.output['daya_ac']
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none")
ax.set_xlabel("Suhu (°C)"); ax.set_ylabel("Kelembaban (%RH)"); ax.set_zlabel("Daya AC (%)")
ax.set_title("Permukaan Kontrol Fuzzy")
ax.view_init(elev=25, azim=-130)
fig.colorbar(surf, shrink=0.6)
plt.tight_layout()
plt.savefig("grafik_permukaan_kontrol.png", dpi=130)
tampilkan()
print("Grafik berhasil dibuat!")
