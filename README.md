[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://suzuki-bo-hbr3gnecxkrayfs7vvsjt2.streamlit.app/)

# Reaction conditions optimiser

To create a molecule, a chemist in the lab uses a condition set such as a solvent, a base and a ligand to get the best yield. However, testing every combination of those conditions is time-consuming and costly. The aim of this project was to compare the performance of an algorithm that chooses which experiment to run next based on results so far against a baseline random search.

The model used was a Gaussian process with expected improvement as its acquisition function and it was benchmarked on 15 reactant pairs from a dataset of 5760 reactions.

I built this as a self-directed project outside my coursework, to learn Bayesian optimisation and apply it to real reaction data.

![screenshot](notebooks/figures/app-screenshot.png)

# Running

After cloning the repository, run:
```console
uv sync
uv run streamlit run app.py
```
`notebooks/benchmark.ipynb` regenerates `data/res.csv` and takes about 70 minutes.

`notebooks/statistics.ipynb` calculates confidence intervals and performs paired t-tests.

## Results

Bayesian Optimization (BO) outperforms random search (RS) and one-hot encoding outperforms descriptors after 40 experiments. When starting from the same points as RS with knowledge transfer (prior), BO found top-5 reactions 38 percentage points more often than RS. However, adding the prior to one-hot encoding gave no significant improvement, which could be further investigated by adjusting the weights for choosing prior reactions.

The paired difference between one-hot and RS methods is statistically significant, confirming that BO did indeed improve over RS. 


### Success rates of each method
| Method | Top-5 found, 20 exp. | ≥95% of best, 20 exp. | Top-5 found, 40 exp. | ≥95% of best, 40 exp. |
| --- | --- | --- | --- | --- |
| RS | 25% | 38% | 43% | 54% |
| BO, descriptors | 35% | 47% | 63% | 66% |
| BO, one-hot | 45% | 57% | 84% | 78% |
| RS + prior | 29% | 51% | 47% | 61% |
| BO, descriptors + prior | 40% | 57% |	69% | 69% |
| BO, one-hot + prior | 61% | 62% |	85% | 77% |

Top-5: Runs that found top 5 best conditions; ≥95%: Runs that found a reaction within 5% of the maximum yield. Averaged over the 15 pairs.

### Paired comparisons between two methods

Top-5 metric: difference **in percentage points** in the share of runs that found a top-5 condition (first method minus second).

| Comparison | 20 exp. | p | 40 exp. | p |
| --- | --- | --- | --- | --- |
| One-hot vs RS | **+20% ± 11** | 0.001 | **+41% ± 11** | <0.001 |
| One-hot vs descriptors | +11% ± 12 | 0.080 | **+21% ± 10** | <0.001 |
| One-hot + prior vs one-hot | +15% ± 20 | 0.12 | +1% ± 9 | 0.88 |
| RS + prior vs RS | +4% ± 16 | 0.62 | +3% ± 12 | 0.55 |
| One-hot + prior vs RS + prior | **+32% ± 19** | 0.003 | **+38% ± 17** | <0.001 |

<details>
<summary>≥95% of best yield metric</summary>

| Comparison | 20 exp. | p | 40 exp. | p |
| --- | --- | --- | --- | --- |
| One-hot vs RS | **+19% ± 11** | 0.002 | **+24% ± 12** | <0.001 |
| One-hot vs descriptors | **+11% ± 11** | 0.048 | **+12% ± 7** | 0.002 |
| One-hot + prior vs one-hot | +5% ± 14 | 0.49 | −1% ± 4 | 0.50 |
| RS + prior vs RS | +13% ± 17 | 0.11 | +7% ± 11 | 0.20 |
| One-hot + prior vs RS + prior | +11% ± 12 | 0.088 | **+16% ± 12** | 0.014 |

</details>

Mean difference per pair ± 95% confidence interval and p-value from paired t-test over 15 reactant pairs. Bold = significant with p < 0.05.


## How does it work?

Each model is a Gaussian process with expected improvement. For methods with no knowledge transfer each run started from 10 randomly chosen experiments, whereas the ones with prior yields started with 5 random and 5 conditions with the highest prior yield values. The prior yield was the average yield the same condition combination gave for 14 other reactant pairs, excluding the pair in question to prevent data leaks.

The data was encoded using two different methods: descriptors which were the numeric chemical properties of each solvent, ligand and base (such as polarity, pKa, molecular weight); one-hot encoded data which simply marked with a boolean what ligand, base and solvent were used.

The benchmark was run over 10 seeds for each reactant pair, starting at 10 initial points and running for another 30 experiments, together counted as 40 experiments. Then two metrics were used to measure the performance of each method: top-5 found: the share of runs that had found at least one top 5 reaction; ≥95% of best: the share of runs that had found at least one reaction within 5% of the best.

## Limitations

 - Each pair and method was run 10 times therefore the per-pair figures are rough and the differences of a few points between models are within noise.
 - Prior assumes complete screens of 14 reactant pairs and actual labs would have less historical data.
 - For a few problematic pairs, the prior yields method is misled and performs worse; future work could implement weights across pairs.

## Credits

### Author 

Developed by Giorgi Karenka | [<img src="notebooks/figures/linkedin-logo.png" alt="LinkedIn" width="14">](https://www.linkedin.com/in/giorgi-karenka-a64b9a43b/) | [<img src="notebooks/figures/github-logo.png" alt="Github" width="14">](https://github.com/giokar1/)

### Dataset source

Damith Perera et al., A platform for automated nanomole-scale reaction screening and micromole-scale synthesis in flow. Science 359, 429-434(2018). Accessed 06.10.2026, DOI: 10.1126/science.aap9112

### AI use

The interactive plot function plot_trajectory_plotly in baseline/plots.py was generated by Claude (Anthropic) and tested by me. Claude was further used for code review, debugging advice and benchmarking design. All the remaining code was written by me.