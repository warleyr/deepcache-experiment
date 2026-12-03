| Método | Latência média (s) | Speedup | Pico de VRAM (MB) | Passos completos executados (de 50) | CLIP Score médio | LPIPS médio vs. sem cache |
|---|---:|---:|---:|---:|---:|---:|
| Stable Diffusion sem cache | 11.994 | 1.00x | 3835.8 | 50.0 | 0.3477 | 0.0000 |
| DeepCache oficial | 4.674 | 2.57x | 3949.9 | 17.0 | 0.3433 | 0.1632 |
| DeepCache adaptativo (tau=0.015) | 10.865 | 1.10x | 3949.9 | 50.0 | 0.3477 | 0.0000 |
