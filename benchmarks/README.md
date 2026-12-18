# benchmarks of CinC and CPSC challenges, and using other databases

a large part are migrated from other DeepPSP repositories; all of them are rewritten on the current APIs of `torch_ecg`, as `python -m benchmarks.train_*.train` command line programs

| Benchmark                            | Architecture              | Source                                                  | Finished           | Updated            | Tested             |
| -------------------------------------| ------------------------- | ------------------------------------------------------- | ------------------ | ------------------ | ------------------ |
| [CinC2020](train_crnn_cinc2020/)     | CRNN                      | [DeepPSP/cinc2020](https://github.com/DeepPSP/cinc2020) | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: |
| [CinC2021](train_crnn_cinc2021/)     | CRNN                      | [DeepPSP/cinc2021](https://github.com/DeepPSP/cinc2021) | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: |
| [CinC2022](train_mtl_cinc2022/)[^1]  | Multi Task Learning (MTL) | [DeepPSP/cinc2022](https://github.com/DeepPSP/cinc2022) | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: |
| [CinC2023](train_crnn_cinc2023/)[^1] | CRNN                      | [DeepPSP/cinc2023](https://github.com/DeepPSP/cinc2023) | :heavy_check_mark: | :heavy_check_mark: | :x:              |
| [CPSC2019](train_multi_cpsc2019/)    | SequenceTagging/U-Net     | NA                                                      | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: |
| [CPSC2020](train_hybrid_cpsc2020/)   | CRNN/SequenceTagging      | [DeepPSP/cpsc2020](https://github.com/DeepPSP/cpsc2020) | :heavy_check_mark: | :x:                | :x:                |
| [CPSC2021](train_hybrid_cpsc2021/)   | CRNN/SequenceTagging/LSTM | [DeepPSP/cpsc2021](https://github.com/DeepPSP/cpsc2021) | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: |
| [LUDB](train_unet_ludb/)             | U-Net                     | NA                                                      | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: |

[^1]: Although `CinC2022` dealt with acoustic cardiac signals (phonocardiogram, PCG), `CinC2023` dealt with electroencephalogram (EEG) signals, the tasks and signals can be treated similarly.

## Known Issues

1. Slicing data for CPSC2021 is too slow. An offline generated (sliced) dataset is hosted at [Kaggle](https://www.kaggle.com/wenh06/cpsc2021-sliced).
2. Dataset for LUDB is too slow
3. the command line programs of CinC2020, CinC2023, CPSC2020 and CPSC2021 have no automated test (the other four are exercised by the tests in [`test/test_pipelines`](../test/test_pipelines))
