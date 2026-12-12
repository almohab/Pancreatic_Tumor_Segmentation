| method         | size     |   n |   tumor_dsc |   lesion_sens |
|:---------------|:---------|----:|------------:|--------------:|
| PGSeg_warmup   | <20 mm   |  20 |        26.7 |          65   |
| PGSeg_warmup   | 20–40 mm |  34 |        44.8 |          91.2 |
| PGSeg_warmup   | ≥40 mm   |   2 |        77.3 |         100   |
| nnUNet         | <20 mm   |  20 |        33.8 |          70   |
| nnUNet         | 20–40 mm |  34 |        57.5 |          91.2 |
| nnUNet         | ≥40 mm   |   2 |        75.5 |         100   |
| unet3d         | <20 mm   |  20 |        25.6 |          65   |
| unet3d         | 20–40 mm |  34 |        52.5 |          94.1 |
| unet3d         | ≥40 mm   |   2 |        63.1 |         100   |
| vnet           | <20 mm   |  20 |        13.4 |          40   |
| vnet           | 20–40 mm |  34 |        36.2 |          73.5 |
| vnet           | ≥40 mm   |   2 |        56.9 |         100   |
| attention_unet | <20 mm   |  20 |        21   |          55   |
| attention_unet | 20–40 mm |  34 |        37.2 |          79.4 |
| attention_unet | ≥40 mm   |   2 |        47.4 |         100   |
| A0_softmax     | <20 mm   |  20 |        28   |          65   |
| A0_softmax     | 20–40 mm |  34 |        49.8 |          88.2 |
| A0_softmax     | ≥40 mm   |   2 |        67.8 |         100   |