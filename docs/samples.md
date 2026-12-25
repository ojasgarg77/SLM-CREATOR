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

## Part 2: With Repetition Penalty (`repetition_penalty=1.2`)

### Sample 4: Full Paper Opener (`[title]` + `[abstract]`)

**Prompt:**
```text
[title] scaled dot-product attention in deep neural networks [abstract] we investigate the mathematical properties of multi-head self-attention and prove that
```

**Model Output:**
```text
 the linear combination of linear transformations in a fully connected layer is non-linear.

we then show that this results with lower and upper bounds of spectral norm and kernel methods for gradient descent, which are similar to the kernel of linear regression by the standard gaussian covariance, we use the gradient flow (stochastic) to approximate any random matrix $\mathcal{X}$ and the variance $\widetilde{\eta}$ over the same distribution with an empirical measure $\widetilde{\eta}=1/n$. our result shows that gd converges to a quadratic loss with respect to the loss $\nabla_{x}\mathcal{L}$ under the uniform distribution on $\mathbb{S}^{d-1}\times\mathbb{R}^{d}$ such that $\|\nabla_{x}f(\cdot)\|_{2}^{2}=\frac{1}{n}\|W\|_{F}^{2}=2\sigma^{2}.$ for $t=1
```

---

### Sample 5: Theorem & Proof Trigger (`[section]` + `[eq]` → `[proof]`)

**Prompt:**
```text
[section] 3 convergence analysis [body] theorem 1. let $f : \mathbb{R}^{d} \to \mathbb{R}$ be an $l$-smooth convex function. then gradient descent with step size $\eta \le \frac{1}{l}$ satisfies [eq]
```

**Model Output:**
```text
 $\min_{j=1,\ldots,L}\left(\prod_{i=1}^{L}l_{k}\right)^{2}\leq\frac{1}{l}b^{l}.$

[proof] the proof is given by induction on $N$ and lemma 5. suppose $n$ is a constant depending on $n$ and $n\in\mathbb{N}$. then for any $x\in\mathbb{R}^{d}$ there exists a constant $c_{0}>0$ such that $\mathcal{F}(w)\leq c$ and $\mathcal{E}(w)\leq c_{k}(\mathfrak{p})\leq b^{\ast}$. note that $\mathcal{F}(w)\leq\sum_{i=1}^{\in f ty}c_{i}$ for all $t\in[0,T]$.
```

---

### Sample 6: Backpropagation & Multi-Line Equation (`[section] 2.1`)

**Prompt:**
```text
[section] 2.1 backpropagation through residual connections [body] consider a deep neural network with $l$ residual blocks. the gradient of the empirical risk $\mathcal{l}(\theta)$ with respect to the hidden state $h_{k}$ is given by [eq]
```

**Model Output:**
```text
 $f_{k}(x)=\sum_{t=0}^{n-1}\frac{\partial^{2}}{\partial x_{j}}g_{k}(x),$

where $l=d+3$, and $\sigma=\in f ty$, $\mu=0$. the learning rate of this network is often referred to as an adaptive weight initialization [cite]. as a result, the optimization process (as illustrated in figure 1 shows), it is possible to apply to different types of linear networks in the forward pass:

[eq] $\begin{split}f_{i}&:=\phi_{i}+\nabla_{\omega}f_{i},\quad\text{and}\quad\omega\coloneqq\text{for}i\in\{0,\dots,n\},\\ \operatorname*{arg\,max}_{a}c\left[\sigma^{2}\right],&r>0,\\ &\ldots&r\
```

---

### Sample 7: Bare Concept & OOD Stress Tests (`what is attention` & `new york city`)

**Prompt:**
```text
what is attention
```

**Model Output:**
```text
 that have been widely used in machine learning [cite].

in this section, we show how the information can be characterized by a single layer of each neuron at each layer. let $\Phi$ denote the output output and outputs the weight vector at each layer. let $x_{i}\in\{0,1,\dot s,n\}$ be an input space of neuron $i$ and $w$ denote a feature vector $a:\mathbb{R}^{m}\times\mathbb{R}^{d}\to\mathbb{R}$ and the vector $b=\mathbb{R}^{d_{i}\times d_{i}}\times\mathbb{R}$ is the unit vector of neurons with weights $\theta$. in practice, $\theta$ is a function of neurons $\theta$, which is defined as $d_{n}(\theta)=\frac{\partial^{2}}{\partial\theta^{2
```

**Prompt:**
```text
new york city
```

**Model Output:**
```text
 (\(\hat{\rho}\)) and using this observation.

the following lemma shows the expected risk of the risk bound on \(\rho\), when we get that the empirical risk converges to a constant value \(\delta\) in the setting where the risk is close to zero. in particular, if the function satisfies the objective value of a function \(\hat{\rho}=\min\{\sigma^{\prime},\max\{1,2,\dot s\}\) and any \(\rho\)-strongly convex functions, then for any \(k\in[0,2,\dot s,k]\),

[eq] \(\displaystyle\frac{1}{2}\lambda^{2}_{j}(\hat{\rho}+\hat{\rho}+1)^{j}\geq\frac{c_{j}}{\sqrt{d_{j}}m}\leq\frac{c_{j}}{2}.\)

for \(a_{j}\), we can
```

---

## Key Observations (v1 Checkpoint)
* **Domain & Structural Lock:** Coherently generates arXiv-style academic prose, subsection numbering (`3.1.2.1`), multi-line `split` LaTeX math, and structural transitions (`[eq]` → `[proof]`).
* **Impact of Repetition Penalty (`1.2`):** Completely eliminates the phrase-looping seen in Sample 1 (`"attention mechanism"`) and equation tautologies in Sample 3, allowing multi-paragraph arguments to progress cleanly.
* **Structured Prompting:** Providing native document tags (`[title]`, `[abstract]`, `[section]`) anchors topic adherence far better than bare single-word prompts.
* **Hyperspecialization:** Even out-of-distribution inputs (`nyc`, `new york city`) get mapped directly into empirical risk bounds and strongly convex optimization proofs.
* **v1 Corpus Artifacts Visible:** Split LaTeX macros from the earlier v1 cleaning pass (such as `\in f ty` and `\dot s`) surface occasionally in generations—an issue directly addressed by `math_cleaner.py` in the v2 corpus.