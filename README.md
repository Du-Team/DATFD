# DATFD



## Project Structure

```
DATFD/
├── data_provider/
│   ├── data_factory.py
│   └── data_loader.py
├── dataset/				# datasets       
│   ├── electricity.csv
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   ├── ETTm2.csv
│   ├── traffic.csv
│   └── weather.csv
├── exp/
│   ├── exp_basic.py
│   └── exp_long_term_forecasting.py
├── models/
│   └── DATFD.py
├── scripts/
│   ├── ETTh1.sh
│   └── ETTm1.sh
├── utils/
│   ├── augmentation.py
│   ├── dtw_metric.py
│   ├── metrics.py
│   ├── print_args.py
│   ├── timefeatures.py
│   └── tools.py
├── requirements.txt
└── run.py                     # Main training script
```



## Requirements

```
pip install -r requirements.txt
```



## Datasets

Begin by downloading the required datasets. All datasets are conveniently available at [Autoformer](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy?authuser=1). Create a nested folder named `./data_provider/dataset` and neatly organize all the data files as shown below:

Plaintext

```
dataset/				# datasets       
├── electricity.csv
├── ETTh1.csv
├── ETTh2.csv
├── ETTm1.csv
├── ETTm2.csv
├── traffic.csv
└── weather.csv
```



## Start Examples

**ETTh1 Dataset (Multivariate Forecasting)**

```bash
sh ./scripts/ETTh1.sh
```

**ETTm1 Dataset (Multivariate Forecasting)**

```bash
sh ./scripts/ETTm1.sh
```

For more related researches, please visit my homepage: https://dumingjing.github.io/. For data and discussion, please message Mingjing Du (杜明晶@江苏师范大学): [dumj@jsnu.edu.cn](mailto:dumj@jsnu.edu.cn).
