# Değerlendirme raporu

PILOT: EyePACS 600 hasta/1.200 görüntü (420/90/90 hasta), APTOS 500→498 (kopya taraması sonrası). Yalnızca ResNet50 CE ve CORAL çalıştırıldı.

## EyePACS kilitli iç test

| Koşul | Durum | n | Acc | macro-F1 | QWK | MAE | ≥2 hata | R0 | R1 | R2 | R3 | R4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-CE | ölçüldü | 180 | 0.711 | 0.304 | 0.376 | 0.517 | 0.200 | 0.924 | 0.000 | 0.143 | 0.500 | 0.000 |
| R-WCE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| R-FL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| R-CORAL | ölçüldü | 180 | 0.728 | 0.235 | 0.553 | 0.461 | 0.172 | 0.985 | 0.000 | 0.000 | 0.000 | 0.500 |
| D-CE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| D-WCE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| D-FL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| D-CORAL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| E-CE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| E-WCE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| E-FL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| E-CORAL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |

## APTOS 2019 dış test

| Koşul | Durum | n | Acc | macro-F1 | QWK | MAE | ≥2 hata | R0 | R1 | R2 | R3 | R4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-CE | ölçüldü | 498 | 0.703 | 0.412 | 0.767 | 0.428 | 0.124 | 0.914 | 0.000 | 0.831 | 0.308 | 0.125 |
| R-WCE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| R-FL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| R-CORAL | ölçüldü | 498 | 0.588 | 0.308 | 0.731 | 0.697 | 0.255 | 0.992 | 0.059 | 0.074 | 0.038 | 0.900 |
| D-CE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| D-WCE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| D-FL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| D-CORAL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| E-CE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| E-WCE | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| E-FL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |
| E-CORAL | çalıştırılmadı | — | — | — | — | — | — | — | — | — | — | — |

## CE vs CORAL — EyePACS kilitli iç test (eşleştirilmiş bootstrap, birim: hasta)

Fark = CORAL − CE. MAE ve ≥2 hata için negatif fark CORAL lehinedir.

| Omurga | Ölçüt | CE | CORAL | Fark | %95 GA | GA 0'ı dışlar |
|---|---|---|---|---|---|---|
| resnet50 | mae (birincil) | 0.517 | 0.461 | -0.056 | [-0.156, 0.044] | hayır |
| resnet50 | severe_error_rate (birincil) | 0.200 | 0.172 | -0.028 | [-0.078, 0.022] | hayır |
| resnet50 | qwk | 0.376 | 0.553 | 0.177 | [0.068, 0.284] | evet |
| resnet50 | macro_f1 | 0.304 | 0.235 | -0.069 | [-0.183, 0.085] | hayır |

## CE vs CORAL — APTOS 2019 dış test (eşleştirilmiş bootstrap, birim: görüntü)

Fark = CORAL − CE. MAE ve ≥2 hata için negatif fark CORAL lehinedir.

| Omurga | Ölçüt | CE | CORAL | Fark | %95 GA | GA 0'ı dışlar |
|---|---|---|---|---|---|---|
| resnet50 | mae (birincil) | 0.428 | 0.697 | 0.269 | [0.171, 0.361] | evet |
| resnet50 | severe_error_rate (birincil) | 0.124 | 0.255 | 0.131 | [0.082, 0.177] | evet |
| resnet50 | qwk | 0.767 | 0.731 | -0.037 | [-0.088, 0.013] | hayır |
| resnet50 | macro_f1 | 0.412 | 0.308 | -0.104 | [-0.163, -0.040] | evet |

## İç → dış fark (dış − iç)

| Koşul | ΔMAE | Δ≥2 hata | ΔQWK | Δmacro-F1 |
|---|---|---|---|---|
| R-CE | -0.089 | -0.076 | 0.391 | 0.109 |
| R-CORAL | 0.236 | 0.083 | 0.178 | 0.073 |
