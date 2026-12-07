"""drgrade — Açıklanabilir derin öğrenme ile fundus görüntülerinden DR şiddet derecelendirmesi.

TÜBİTAK 2209-A projesi araştırma yazılımı. Klinik tanı aracı değildir.

Modül düzeni:
  Torch gerektirmeyen : utils, ids, split, dedup, ordinal, metrics, stats, report, synthetic
  Torch gerektiren    : data, models, losses, train, evaluate, gradcam
"""

NUM_CLASSES = 5
CLASS_NAMES = ["0-Normal", "1-Hafif", "2-Orta", "3-Siddetli", "4-Proliferatif"]
__version__ = "0.1.0"
