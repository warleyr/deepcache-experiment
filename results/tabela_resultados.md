| Método | Latência média (s) | Speedup | Pico de VRAM (MB) | Passos completos executados (de 50) | CLIP Score médio | LPIPS médio vs. sem cache |
|---|---:|---:|---:|---:|---:|---:|
| Stable Diffusion sem cache | 10.631 | 1.00x | 3835.8 | 50.0 | 0.3038 | 0.0000 |
| DeepCache oficial | 4.629 | 2.30x | 3949.9 | 17.0 | 0.3163 | 0.1998 |
| DeepCache adaptativo (tau=0.015) | 11.081 | 0.96x | 3949.9 | 50.0 | 0.3038 | 0.0000 |
