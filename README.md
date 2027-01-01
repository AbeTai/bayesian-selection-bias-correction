# Bayesian Selection Bias Correction

偏って集まったサンプルから、母集団の割合 $P(Y=1)$ をベイズ推定する手法の実装です。

学部の卒業研究と [JSAI 2023 の発表](https://www.jstage.jst.go.jp/article/pjsai/JSAI2023/0/JSAI2023_1G3GS102/_article/-char/ja)をもとに、コードを整理して書き直しました。下の図表はこのリポジトリのコードで計算したもので、論文の数値を再現するものではありません。

## 問題設定

アンケートの回答者が特定の年齢層に偏る場合のように、共変量 $X$ に応じて観測されやすさが変わると、標本平均は母集団の割合からずれます。ここでは次を仮定します。

- 観測されるかどうか $Z$ は $X$ だけで決まる（$Y \perp Z \mid X$）
- 母集団での $X$ の分布は既知（国勢調査などから分かる）
- $Y$ は $X$ のロジスティック回帰モデルに従う

## 手法

観測データ $D$ から係数 $\beta$ の事後分布を求め、母集団の $X$ の分布で平均します。

$$
\hat{p} = \int\!\!\int \sigma(\beta_0 + \beta_1 x)\, p(x)\, p(\beta \mid D)\, dx\, d\beta
$$

これは KL ダイバージェンスを損失としたときのベイズ最適な推定量です。事後分布は Pólya-Gamma データ拡大による Gibbs サンプリング、$x$ の積分は Gauss-Hermite 求積で計算します。

## 結果

$\beta$ を事前分布から 200 回生成し、真の割合との KL ダイバージェンスの平均（ベイズリスク）を比べました。小さいほど良い推定です。

| サンプルサイズ | 標本平均 | 最尤法 | ベイズ（提案） |
|---:|---:|---:|---:|
| 50 | 0.17964 | 0.00914 | **0.00596** |
| 100 | 0.14045 | 0.00335 | **0.00326** |
| 200 | 0.13448 | 0.00221 | **0.00188** |
| 400 | 0.13342 | 0.00136 | **0.00132** |
| 800 | 0.14404 | 0.00045 | 0.00045 |

![サンプルサイズごとのベイズリスク](figures/risk_by_sample_size.png)

- 標本平均の誤差は、サンプルを増やしても減らない。
- モデルを使う 2 手法は偏りを補正できる。ベイズ推定の利点はサンプルが少ないときに出て、サンプルが増えると最尤法との差はほぼなくなる。

選択の偏りの強さを変えた結果は [figures/risk_by_selection_center.png](figures/risk_by_selection_center.png) にあります。

## 使い方

[uv](https://docs.astral.sh/uv/) が必要です。

```bash
uv sync
uv run pytest
uv run python scripts/run_experiments.py   # 図を再生成（2 分ほど）
```

```python
import numpy as np
from selection_bias import Covariate, bayes, draw_biased_sample, population_proportion

rng = np.random.default_rng(0)
covariate = Covariate(mean=0.0, std=3.0)
beta = np.array([-0.5, 1.0])

x, y = draw_biased_sample(beta, covariate, n_samples=100, center=2.0, rng=rng)
print("true  :", population_proportion(beta, covariate))
print("biased:", y.mean())
print("bayes :", bayes(x, y, covariate, np.zeros(2), 10 * np.eye(2), rng))
```

## 構成

```
src/selection_bias/
  data.py         母集団と偏ったサンプリング
  gibbs.py        Pólya-Gamma Gibbs サンプラー
  estimators.py   標本平均・最尤法・ベイズ推定
  metrics.py      KL ダイバージェンス
  experiment.py   ベイズリスクの評価
scripts/run_experiments.py
tests/
```

## 参考文献

- N. G. Polson, J. G. Scott, J. Windle, "Bayesian Inference for Logistic Models Using Pólya–Gamma Latent Variables," *JASA*, 2013.
