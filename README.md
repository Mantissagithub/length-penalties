# Thinking-Token Length Penalties: Capped-Linear vs Concave

Blog post: [How the Shape of a Length Penalty Changes Reasoning](https://www.pradheep.dev/blogs/length-penalties)

Can a length penalty make a reasoning model think less without getting worse?
I trained `Qwen/Qwen3-1.7B` with GRPO on GSM8K using two penalty shapes,
DeepSeek's capped linear and Composer's concave. One seed and 100 steps per
arm, so treat the results as a hint, not proof.

## The Two Penalties

A correct answer gets $2 + r_{\text{length}}(L)$, where $L$ is the number of
thinking tokens. Wrong or unfinished answers get 0.

Note: here the length penalty applies to correct answers only. Both reports
add it to every response's reward, so long wrong answers are pushed to be
shorter too. Here they get no length signal at all.

- **DeepSeek (capped linear):** $r = -\min(\text{cap},\ \text{strength} \cdot L/T)$.
  Grows with length, then goes flat at the cap.
- **Composer (concave):** $r = -\text{anchor} \cdot g(L)/g(T)$ with
  $g(L) = \frac{1-(1+\kappa L)^{1-q}}{\kappa(q-1)}$, $q = 1.5$. Keeps growing,
  but more slowly for longer answers.

Both cost −0.5 at $T = 512$ tokens, so only the shape differs. Past 512 they
split: at 4096 tokens Composer costs more than twice as much.

![penalty shapes](figures/fig_penalty_shape.png)

In [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) (sec. 5.1.4) the
strength also depends on a requested reasoning effort $b$:
$k(b) = k_0\, e^{-(b - b_{\min})/\tau}$. Higher effort means a gentler slope,
so the line goes flat later, at $x = C/k(b)$ where $x = L/T$. This repo trains at one fixed
effort, which is the $b = 25$ line below ($k_0$ and $\tau$ are illustrative,
the report doesn't give them).

![capped linear across effort levels vs concave](figures/fig_penalty_math.png)

## Setup

Three arms that differ only in reward: **baseline** (no penalty,
`qwen_normal.py`), **deepseek** and **composer** (`qwen_length.py --penalty
...`). Same data order and seed, one GSM8K prompt per step with 4 completions,
4096-token limit, LoRA rank 16. TRL 1.15.0 GRPO + vLLM, about 15 min per arm
on one A100 40 GB.

## Training

![thinking length over training](figures/fig_thinking_roll.png)
![correct rate over training](figures/fig_correct_roll.png)

Every arm sees the same prompt at each step, so these lines mostly move
together with how hard that prompt is, not with training.

![thinking length by prompt difficulty](figures/fig_difficulty.png)

A prompt is "hard" if under 40% of its 12 completions (3 arms × 4) were
correct. Hard prompts take about twice the tokens and hit the limit 23% of the
time. 11 of the 17 land in the second half, which is why length rises late.
Within a tier the penalty changes length by 60 tokens at most; composer is
shortest on easy and medium prompts.

## Results

Greedy GSM8K, 128 held-out questions:

| arm | accuracy | total tokens | correct per 1000 tokens |
| --- | --- | --- | --- |
| frozen base | 54.7% | 167k | 0.42 |
| baseline | 64.1% | 160k | 0.51 |
| deepseek | 65.6% | 171k | 0.49 |
| **composer** | **65.6%** | **153k** | **0.55** |

![gsm8k greedy eval](figures/fig_eval_bars.png)

Both penalties keep accuracy. Only composer cuts tokens here (4% fewer than
baseline). DeepSeek doesn't, likely because most answers are already past its
cap.

pass@4 (64 questions, 4 samples at temperature 0.8). Hollow dot: one sample
correct. Filled dot: at least one of 4 correct.

![gsm8k pass@4](figures/fig_pass4_gsm8k.png)
![math-500 pass@4](figures/fig_pass4_math500.png)

DeepSeek is best on GSM8K (90.6%), composer on the harder MATH-500 (25.0%).

## Strength Ablation

Strength 0.125, 0.5 and 0.75 for each shape. Separate eval run, so the
frozen base scores 58.6% here.

![strength sweep](figures/fig_strength_sweep.png)

| arm | accuracy | total tokens |
| --- | --- | --- |
| frozen base | 58.6% | 168,890 |
| baseline | 64.1% | 161,090 |
| deepseek 0.125 / 0.5 / 0.75 | 63.3% / 63.3% / 64.8% | 162k / 153k / 160k |
| composer 0.125 / 0.5 / 0.75 | 64.1% / **68.0%** / 60.2% | 157k / 158k / 168k |

Composer 0.5 is the best arm (68.0%); at 0.75 its never-flat cost hurts
accuracy. Deepseek 0.5 was the shortest arm in this re-run (153k vs 171k in
the first), so token savings are not stable across runs.

![pass@4 by strength](figures/fig_strength_pass4.png)
![thinking length, ablation arms](figures/fig_strength_thinking_roll.png)
![correct rate, ablation arms](figures/fig_strength_correct_roll.png)

## Takeaways

- Both shapes keep accuracy at strength 0.5.
- Token savings are small and vary by run: composer saved tokens in both
  runs, deepseek in one.
- The capped penalty stops pushing once answers pass the cap, and most do.
- The concave penalty needs care: 0.5 works, 0.75 is too strong.
- Limits: one seed; gaps between arms are a few questions out of 128.
  Paired bootstrap CIs are in `runs/analysis-local/`.

## Follow-up results on MATH-500

The original GSM8K run compares DeepSeek's capped linear penalty with
Composer's concave penalty. The follow-up compares three ways to apply
a capped linear penalty. Both used Qwen3-1.7B and scored 128 held-out
questions with greedy decoding. The benchmarks and training runs differ.

![Greedy accuracy and mean output tokens for the original GSM8K linear and concave penalties and the MATH-500 follow-up](figures/fig_linear_concave_comparison.png)

The follow-up trained for 40 steps per arm on medium-difficulty MATH with
one seed and four completions per prompt. Evaluation used the integer-answer
subset of MATH-500 and a 4,096-token limit.

| Arm | Correct | Accuracy | Mean output tokens | Hit token limit |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | 88/128 | 68.8% | 2,605 | 28.9% |
| **No penalty** | **92/128** | **71.9%** | **2,579** | **25.8%** |
| Correct-only thinking | 87/128 | 68.0% | 2,591 | 29.7% |
| Mixed-group thinking | 82/128 | 64.1% | 2,618 | 32.8% |
| Mixed-group full output (INTELLECT-4 style) | 91/128 | 71.1% | 2,614 | 28.1% |

![MATH-500 accuracy and token changes versus the no-penalty control with paired 95% bootstrap intervals](figures/fig_intellect_paired.png)

The full-output arm solved one fewer question than the trained control and
averaged 35 more output tokens per attempt. The paired 95% interval ran from
52 fewer to 121 more tokens. Each mixed arm charged just one valid wrong
training completion, so this run offers little evidence about whether
charging wrong attempts shortens them.

## Reproducing

```bash
# train one arm (about 15 min on one A100 40 GB)
accelerate launch qwen_normal.py --model qwen-small --use-vllm --dataset gsm8k \
  --steps 100 --max-completion-length 4096 --norm 512 \
  --composer-k 0.001953125 --seed 42 --output runs/arms/base
# penalty arms: qwen_length.py with --penalty deepseek --strength 0.5 --cap 0.5
#               (or --penalty composer), other flags the same

# evaluate and compare
python evaluate.py --model qwen-small \
  --adapter deepseek=runs/arms/ds --adapter composer=runs/arms/co \
  --dataset gsm8k --samples 128 --output runs/eval/gsm8k
python analyze.py --eval-dir runs/eval/gsm8k --arm deepseek --arm composer \
  --output runs/analysis.json

# figures (read from runs/logs and runs/analysis-local)
python plot.py && python fig_sweep.py && python fig_strength_bars.py && python fig_strength_roll.py
```

Adapters on Hugging Face:

- <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" width="18" height="18" alt="Hugging Face"> **baseline**: [Pradheep1647/grpo-think-len-baseline](https://huggingface.co/Pradheep1647/grpo-think-len-baseline)
- <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" width="18" height="18" alt="Hugging Face"> **capped-linear**: [Pradheep1647/grpo-think-len-capped-linear](https://huggingface.co/Pradheep1647/grpo-think-len-capped-linear)
- <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" width="18" height="18" alt="Hugging Face"> **concave**: [Pradheep1647/grpo-think-len-concave](https://huggingface.co/Pradheep1647/grpo-think-len-concave)

Run archives are in
`runs/logs/length-qwen17-run-38c53964/` and
`runs/logs/length-qwen17-ablation-fd2b4145/` (gitignored).

## References

- DeepSeek-AI. *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*, 2026.
  Capped linear length penalty with effort control, sec. 5.1.4 and app. C.
  [![PDF](https://img.shields.io/badge/PDF-arXiv%202609.19969-B31B1B?logo=adobeacrobatreader&logoColor=white)](https://arxiv.org/pdf/2609.19969)
- Cursor Research Team. *Composer 2 Technical Report*, 2026.
  Concave length penalty $\frac{(1+kx)^{1-q}-1}{k(1-q)}$.
  [![PDF](https://img.shields.io/badge/PDF-arXiv%202603.24477-B31B1B?logo=adobeacrobatreader&logoColor=white)](https://arxiv.org/pdf/2603.24477)
