# R2 — acquisition parameters of the hospital PD/IW scans (segmentation development and test)

160 hospital scans in the dataset; 160 matched to a DICOM series (160 headers read); 0 unmatched.
Match quality: description 160, number of sections 160, matrix 160 of 160.

Values are median (range).

| Vendor | Field | Scanner models | n | TR (ms) | TE (ms) | Flip angle (°) | Echo train length | Pixel bandwidth (Hz) | In-plane pixel (mm) | Section thickness (mm) | Sections | Fat suppression |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| GE | 1.5 T | Signa HDxt (26) | 26 | 3667 (3383–3950) | 28 (26–29) | 90 (90–90) | 8 (8–8) | 122 (122–139) | 0.31 (0.31–0.35) | 3.0 (3.0–3.0) | 33 (30–35) | spectral fat saturation 26 |
| GE | 3 T | DISCOVERY MR750w (12) | 12 | 4068 (3855–4836) | 34 (33–37) | 111 (111–111) | 8 (8–8) | 163 (163–163) | 0.31 (0.31–0.31) | 3.0 (3.0–3.0) | 34 (32–37) | spectral fat saturation 12 |
| Philips | 1.5 T | Achieva (4) | 4 | 4687 (4131–4773) | 25 (25–25) | 90 (90–90) | 12 (12–12) | 324 (322–340) | 0.29 (0.29–0.29) | 3.0 (3.0–3.0) | 30 (26–30) | SPIR 4 |
| Philips | 3 T | Ingenia CX (34), Achieva dStream (3) | 37 | 2500 (2500–3739) | 30 (30–30) | 90 (90–90) | 10 (8–10) | 296 (234–651) | 0.31 (0.30–0.35) | 3.0 (3.0–3.0) | 32 (27–37) | spectral fat saturation 26, SPAIR 11 |
| Siemens | 3 T | Skyra (46), Skyra_fit (30), TrioTim (4), Biograph_mMR (1) | 81 | 5240 (2950–5760) | 11 (10–46) | 150 (120–150) | 7 (7–9) | 220 (138–225) | 0.36 (0.18–0.56) | 2.0 (2.0–4.0) | 50 (27–55) | spectral fat saturation 76, SPAIR 5 |
| All |  |  | 160 | 4295 (2500–5760) | 28 (10–46) | 130 (90–150) | 8 (7–12) | 220 (122–651) | 0.31 (0.18–0.56) | 3.0 (2.0–4.0) | 33 (26–55) |  |

Acquisition type: {'2D': 160}; scanning sequence: {'SE': 160}.
Field strength: {3.0: 130, 1.5: 30}; vendor: {'Siemens': 81, 'Philips': 41, 'GE': 38}; participants: 153.
