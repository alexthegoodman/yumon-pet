# Self-Organizing Layers

Moving beyond local $n$-grams means shifting from **surface adjacency** (what tokens sit next to each other) to **structural, geometric, or dynamical organization** (how concepts relate across distance, hierarchy, and timescale).

Here are five mathematically grounded directions for self-organizing layers that target those higher-order axes.

---

## 1. Differentiable Topological Codebooks (Neural SOMs)

Standard VQ codebooks and product-key memories treat their entries as an unordered bag of discrete vectors. If you impose a **lattice topology** (like a 2D/3D torus) on the codebook, the layer self-organizes into a continuous semantic map—similar to Kohonen’s Self-Organizing Maps, but end-to-end differentiable.

* **Math:** Assign each codebook entry $c_i \in \mathbb{R}^d$ a fixed coordinate $r_i$ on a low-dimensional grid. When an input $x$ selects winner $i^* = \arg\min_i \Vert{}x - c_i\Vert{}^2$, you don't just update $c_{i^*}$—you apply a neighborhood kernel $h(i^*, j) = \exp\left(-\frac{\Vert{}r_{i^*} - r_j\Vert{}^2}{2\sigma^2}\right)$ during the EMA update (or soft-read):

$$y = \sum_{j \in \mathcal{N}(i^*)} \text{softmax}\left(-\frac{\Vert{}x - c_j\Vert{}^2}{\tau}\right) h(i^*, j) \, c_j$$


* **Why it punches above its weight:** Because nearby codes are forced to represent related concepts, you can run tiny, ultra-cheap **local convolutions** directly over the codebook grid. The layer gains smooth interpolation and generalization across unseen combinations without needing massive dense projections.
* **The catch:** Annealing the neighborhood radius $\sigma$ is tricky; too wide and the map blurs, too narrow and it degenerates into a standard unorganized codebook.

## 2. Kronecker-Factored Hopfield Attractors

Instead of organizing by local token sequences, organize by **global latent states** (e.g., "currently inside a JSON object," "sarcastic tone," "solving a math proof"). Modern Hopfield Networks act as continuous associative memories where inputs snap to learned attractor basins.

* **Math:** A standard Hopfield update $x' = \Xi \, \text{softmax}(\beta \Xi^T x)$ scales linearly with the number of stored patterns $M$. To get massive capacity per parameter, factorize the memory matrix as a Kronecker product $\Xi = \Xi_A \otimes \Xi_B$ (or a sum of low-rank products):

$$x' = (\Xi_A \otimes \Xi_B) \, \text{softmax}\big(\beta (\Xi_A \otimes \Xi_B)^T x\big)$$



Using the mixed-product property, you can compute the similarity scores without ever materializing the full $M_A M_B$ matrix.
* **Why it punches above its weight:** You get $O(K^2)$ distinct attractor states for only $O(K)$ parameters. Deeper in the network, this acts as a self-organizing "mode switcher" that snaps noisy residual streams into clean, canonical states.
* **The catch:** High inverse-temperature $\beta$ causes vanishing gradients; you typically need to learn $\beta$ per head or clamp it.

## 3. Hyperbolic Tree-Structured Codebooks

Language is inherently hierarchical (syntax trees, entity taxonomies, code scoping). Euclidean space is notoriously inefficient at embedding trees because its volume grows polynomially with radius, whereas tree nodes grow exponentially.

* **Math:** Place codebook prototypes on the Poincaré ball $\mathbb{B}^d = \{z \in \mathbb{R}^d : \Vert{}z\Vert{} < 1\}$ using the hyperbolic distance:

$$d_{\mathbb{B}}(x, y) = \text{arccosh}\left(1 + 2\frac{\Vert{}x - y\Vert{}^2}{(1 - \Vert{}x\Vert{}^2)(1 - \Vert{}y\Vert{}^2)}\right)$$



Map the residual stream onto the manifold via the exponential map $\exp_0(x)$, route to the nearest prototypes, and project back to the tangent space via $\log_0$.
* **Why it punches above its weight:** General, high-frequency concepts naturally self-organize near the origin (low norm), while rare, hyper-specific entities push out toward the boundary. You get **automatic coarse-to-fine routing**—a single low-dimensional hyperbolic codebook ($d = 16$ or $32$) can represent deep hierarchies that would require hundreds of Euclidean dimensions.
* **The catch:** Numerical instability near the boundary ($\Vert{}z\Vert{} \to 1$) requires careful norm clipping and Riemannian Adam (or working in the Lorentz/hyperboloid model, which is much better behaved in `bfloat16`).

## 4. Holographic Binding Layers (Vector Symbolic Architectures)

Local $n$-grams only capture what is adjacent. What about organizing **relational roles** (Subject–Verb–Object, Key–Value, Variable–Type) regardless of how far apart they appear? Vector Symbolic Architectures (VSAs) do this via algebraic binding.

* **Math:** Maintain a small learned codebook of *role* vectors $R = \{r_1, \dots, r_k\}$. Use **Fourier Holographic Reduced Representations (FHRR)**—where binding is simply element-wise complex multiplication (phase addition) in the frequency domain—to bind incoming token representations $x_t$ to their predicted role $r(x_t)$ and superpose them into a fixed-size state $M_t$:

$$M_t = \lambda M_{t-1} + \mathcal{F}^{-1}\big(\mathcal{F}(r(x_t)) \odot \mathcal{F}(x_t)\big)$$



To query what currently fills role $r_j$, unbind via the complex conjugate: $\hat{x} = \mathcal{F}^{-1}\big(\overline{\mathcal{F}(r_j)} \odot \mathcal{F}(M_t)\big)$.
* **Why it punches above its weight:** It’s $O(L)$ in sequence length and uses almost no parameters, yet it self-organizes a structured, addressable scratchpad. Instead of attention heads wasting capacity learning to copy a variable's type from 500 tokens ago, the layer binds `VARIABLE_TYPE` $\circledast$ `int32` directly into the state.
* **The catch:** Superposition capacity scales roughly linearly with dimension $d$ before cross-talk noise degrades retrieval, so you need a decay factor $\lambda$ or multi-slot partitioning.

## 5. Competitive Spectral / Resonance Banks

Rather than organizing by *content* or *position*, organize by **timescale**. Language operates on nested rhythms: subwords, phrases, sentences, paragraphs, and narrative arcs.

* **Math:** Build a bank of $K$ complex-valued damped oscillators (similar to diagonal SSMs):

$$h_t^{(k)} = e^{(-\alpha_k + i\omega_k)\Delta_t} h_{t-1}^{(k)} + B_k x_t$$



Add a **competitive sparse router** (top-$k$ gating with a load-balancing loss) over the oscillators, while letting $(\alpha_k, \omega_k)$ train freely.
* **Why it punches above its weight:** Under competitive pressure, the oscillators self-organize into a **learned wavelet bank**—some specialize in high-frequency local syntax (fast decay $\alpha$), others lock onto long-range topic drift (near-zero $\alpha$). It decouples temporal memory from the dense FFN entirely.
* **The catch:** Without a mild diversity penalty on $(\alpha_k, \omega_k)$, oscillators tend to collapse toward medium-range frequencies that are easiest to optimize early in training.

---