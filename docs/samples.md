# Qualitative Generation Samples (v1 — 7.08M Parameters)

* **Checkpoint:** `checkpoints/best_model.pt` (`1.159` val BPB, trained on 24M arXiv tokens on RTX 3050 6GB)
* **Sampling Config:** `temperature=0.8`, `top_k=50`, `top_p=0.9`, `max_new_tokens=200`

---

## Sample 1: Domain Concept (`wht is attention`)

**Prompt:**
```text
wht is attention
```

**Model Output:**
```text
. the attention module is used to encode the information from the attention mechanism. the attention module is utilized in this paper, which is a key idea to implement the attention mechanism. in contrast, a transformer-based attention mechanism (with the attention mechanism, the attention mechanism, and attention-based attention mechanisms) is a novel attention mechanism, which has been proposed in the transformer-based transformer. the attention mechanism is applied to the attention mechanism and the self-attention mechanism, which allows the transformer to learn the self-attention layer. it consists of an attention head, the self-attention mechanism and the self-attention mechanism (gft) in the attention mechanism and a key mechanism.

to obtain the attention mechanism, we propose a transformer architecture that enables transformers to learn a single-head attention layer. we can apply our attention mechanism to obtain a linear transformer. we present a linear attention mechanism that is designed for an attention mechanism. we also introduce the attention mechanism for the transformer, as
```

---

## Sample 2: Technical Section Completion (`[section] layer normalization`)

**Prompt:**
```text
[section] layer normalization
```

**Model Output:**
```text
 and output normalization layers. the idea of the forward pass is to reduce the activation function.

the gradient of the activation function is the normalization of the layers, $\alpha$ is the size of the neural network, $\alpha$, and $\alpha$. a second-order approximation can be used to be directly used in the backward pass. this is shown in figure 6.

we show that the gradient can be used as a function of the parameters.

3.1.2.1 gradient and error

we propose a standard method that makes use of adaptive gradients.

the proposed method can be applied to any function $f\in\mathbb{R}^{d}$.

let $\alpha_{1},\alpha_{2},\dots,a_{L}$ be a function, $f\in\mathbb{R}^{d}$, and let $f$ be the function that satisfies the condition number $
```

---

## Sample 3: Out-of-Distribution Stress Test (`nyc`)

**Prompt:**
```text
nyc
```

**Model Output:**
```text
_{2}}\rightarrow\mathbb{r}$, $t>0$.

we first show that the error $\mathcal{l}_{n}(\theta)$ converges to a local minimum of $\mathcal{l}_{n}(\theta)$, i.e.,

[eq] $\mathcal{l}_{n}(\theta)=\left\{\frac{\partial\mathcal{l}_{n}(\theta)}{\partial\theta_{l}},\ \frac{\partial\mathcal{l}_{n}(\theta)}{\partial\theta_{l}}\right\}=\mathcal{l}_{n}(\theta).$

from theorem 2, we have that

[eq] $\mathcal{l}_{n}(\theta)=\mathcal{l}_{n}(\theta)-\mathcal{l}_{n}(\theta)\qquad\mathcal{l}_{n}(\theta)=0.$

[proof] in this proof we shall show that the error bound for $\mathcal{l}_{n}(\theta)$
```

---

## Key Observations (v1 Checkpoint)
* **Domain & Structural Lock:** Coherently generates arXiv-style academic prose, subsection numbering (`3.1.2.1`), balanced LaTeX math, and structural tags (`[eq]`, `[proof]`).
* **Hyperspecialization:** Because v1 is trained exclusively on scientific/ML papers, even out-of-distribution prompts like `nyc` get mapped directly into empirical loss convergence proofs.
* **Repetition Loops:** Without a repetition penalty in `sample_next_token`, the 7.08M base model occasionally repeats key phrases (`"attention mechanism"`), which will be addressed in the next inference update.