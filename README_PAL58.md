# PAL58: STR-AL (Surprise-Triggered Retraining)

Hanya file baru; PAL46–57 dan file yang dikunci PAL50 tidak diubah. Ekstrak di root GrainSet (sejajar dengan `runs`, `feature_cache`, `datasets`).

## Menjalankan

```bash
conda activate grainset-env
bash scripts/run_pal58_serial.sh check                                            # tes CPU + dry-run
bash scripts/run_pal58_serial.sh pilot --prune-internal 2>&1 | tee pal58_pilot.log   # 3 metode, seed 45-49, sampai 10%
bash scripts/run_pal58_serial.sh full  --prune-internal 2>&1 | tee pal58_full.log    # lanjut ke 40%, hasil pilot dipakai ulang
bash scripts/run_pal58_serial.sh report
bash scripts/run_pal58_serial.sh test                                             # SEKALI, setelah semua keputusan final
```

Jika terputus, jalankan perintah yang sama; tahap yang sudah selesai dilewati. Opsi diteruskan ke `run_pal58.py`, misalnya `--seeds 45 46`, `--methods PAL58-STR-K3 PAL58-BADGE-K3`, `--max-budget 20`.

## Metode

| Nama | Jadwal retraining | Komite |
|---|---|---|
| PAL58-BADGE-K3 (pilot) | 5, 10, 20, 30, 40% | 3 |
| PAL58-FIXED-K3 (pilot) | 3, 4, 5, 6.5, 8, 10, 15, 20, 25, 30, 35, 40% | 3 |
| PAL58-STR-K3 (pilot) | dipicu kesalahan komite | 3 |
| PAL58-BADGE-K1 | 5, 10, 20, 30, 40% | 1 |
| PAL58-STR-K1 | dipicu kesalahan komite | 1 |

Semua metode memakai 2% label awal yang sama dengan PAL50, warm-up yang sama per seed, trainer RGB ResNet50 yang sama, dan jumlah label yang sama di 5/10/20/30/40%.

**Aturan STR.** Pool diurutkan dengan BADGE (kode PAL54) memakai rata-rata probabilitas komite dan fitur anggota ke-0. Label dibuka satu per satu. Komite dilatih ulang saat jumlah tebakan salah pada batch ini >= alpha x jumlah label sebelum batch. Batch minimum 0,5% pool; budget yang dilaporkan selalu tepat. Default `--alpha 0.1 --min-batch 0.005`. Untuk nilai lain, pakai `--run-name` baru.

Prefix morphology-margin 5% dari PAL52–57 **tidak** dipakai, karena STR justru mengubah tahap 2–5%. Jadi angka PAL58 tidak berpasangan langsung dengan PAL56/57; pembandingnya adalah PAL58-BADGE.

## Keluaran (`runs/pal58_str/`)

- `seed_*/PAL58-*/curve.csv`: metrik komite (`val_*`) dan anggota ke-0 saja (`single_val_*`) di tiap budget.
- `seed_*/PAL58-*/rounds.csv`: setiap retraining, ukuran batch, dan jumlah tebakan salah.
- `development_summary.csv`, `development_paired.csv`: rata-rata, nAULC, selisih berpasangan, CI 95%, p (tanpa koreksi multiplisitas).
- `test/`, `test_paired.csv`: hanya setelah `test`. Setelah itu training pada folder ini ditolak.

`--prune-internal` menghapus `best.pt` putaran antara (di luar 5/10/20/30/40%) setelah akuisisi berikutnya tersimpan. Resume tetap berfungsi.

## Batasan

- Validasi juga dipakai untuk early stopping, jadi hasilnya bersifat pengembangan, bukan konfirmasi.
- Tes offline menjalankan trainer asli pada 400 gambar kecil buatan di CPU. Data beras, CUDA, dan ResNet50 belum diuji di luar mesin Anda.
- Tidak ada integrasi W&B; log ada di CSV dan terminal.
